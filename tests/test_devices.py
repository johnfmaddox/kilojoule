"""
kj.devices: a compressor, a pump, a fan and a throttling valve, from the
efficiencies they are given.

Each is checked against the same lines worked by hand with the property
lookups, against a closed form where there is one (an ideal gas with
constant specific heats, an incompressible liquid), and by its energy
balance. The steps of each reach the device's own answers.
"""

import logging

import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule import formulas as F
from kilojoule.devices import Compressor, Fan, Pump, Valve
from kilojoule.display._steps import _Lines

R134A = kj.realfluid.Properties("R134a")
WATER = kj.realfluid.Properties("Water")
AIR = kj.idealgas.Properties("Air")


def SI(value, units):
    return float(value.to(units).magnitude)


def compressor(efficiency=0.8, **more):
    found = Compressor(R134A).inlet(p=Quantity(200, "kPa"), x=1)
    return found.solve(p_out=Quantity(1, "MPa"), efficiency=efficiency, **more)


# --------------------------------------------------------------- compressor

def test_a_compressor_by_hand():
    found = compressor(m_dot=Quantity(0.05, "kg/s"))
    p_1, p_2 = Quantity(200, "kPa"), Quantity(1, "MPa")
    h_1, s_1 = R134A.h(p=p_1, x=1), R134A.s(p=p_1, x=1)
    h_2s = R134A.h(p=p_2, s=s_1)
    h_2 = h_1 + (h_2s - h_1)/0.8
    assert SI(found.h_in, "J/kg") == pytest.approx(SI(h_1, "J/kg")) and SI(found.s_in, "J/kg/K") == pytest.approx(SI(s_1, "J/kg/K"))
    assert SI(found.h_out_s, "J/kg") == pytest.approx(SI(h_2s, "J/kg"), rel=1e-12)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(h_2, "J/kg"), rel=1e-12)
    assert SI(found.T_out, "K") == pytest.approx(SI(R134A.T(h=h_2, p=p_2), "K"), rel=1e-12)
    assert SI(found.T_out_s, "K") == pytest.approx(SI(R134A.T(p=p_2, s=s_1), "K"), rel=1e-12)
    assert SI(found.w_in, "J/kg") == pytest.approx(SI(h_2 - h_1, "J/kg"), rel=1e-12)
    assert SI(found.w_in_s, "J/kg") == pytest.approx(0.8*SI(found.w_in, "J/kg"), rel=1e-12)
    assert SI(found.power, "W") == pytest.approx(0.05*SI(h_2 - h_1, "J/kg"), rel=1e-12)
    assert found.pressure_ratio == pytest.approx(5.0) and found.efficiency == 0.8
    assert SI(found.T_in, "K") == pytest.approx(SI(R134A.T(p=p_1, x=1), "K"))
    # the library's formula gives the efficiency back, and its entropy rises
    assert float(F.compressor_isentropic_efficiency(h_e_s=found.h_out_s, h_i=found.h_in, h_e=found.h_out)) == pytest.approx(0.8)
    assert SI(found.entropy_generated, "J/kg/K") > 0
    assert [formula.id for formula in found.formulas] == ["compressor_isentropic_efficiency", "steady_flow_energy"]


def test_an_isentropic_compressor_keeps_the_entropy():
    found = compressor(efficiency=1.0)
    assert SI(found.s_out, "J/kg/K") == pytest.approx(SI(found.s_in, "J/kg/K"), rel=1e-9)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(found.h_out_s, "J/kg"), rel=1e-12)
    # a worse compressor takes more work and leaves hotter
    worse = compressor(efficiency=0.6)
    assert SI(worse.w_in, "J/kg") > SI(compressor().w_in, "J/kg") > SI(found.w_in, "J/kg")
    assert SI(worse.T_out, "K") > SI(found.T_out, "K")


def test_an_ideal_gas_follows_the_isentropic_relation():
    """Air from 300 K through a pressure ratio of 8: with constant specific
    heats the isentropic outlet is T (r_p)^((k-1)/k); the tool's specific
    heat varies with temperature, which makes it a little colder"""
    found = Compressor(AIR).inlet(T=Quantity(300, "K"), p=Quantity(100, "kPa")).solve(pressure_ratio=8, efficiency=0.85)
    constant = 300*8**(0.4/1.4)
    assert SI(found.T_out_s, "K") == pytest.approx(constant, rel=0.01) and SI(found.T_out_s, "K") < constant
    assert SI(found.p_out, "kPa") == pytest.approx(800.0)
    by_pressure = Compressor(AIR).inlet(T=Quantity(300, "K"), p=Quantity(100, "kPa")).solve(p_out=Quantity(800, "kPa"),
                                                                                           efficiency=0.85)
    assert SI(by_pressure.h_out, "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
    # the work is c_p times the temperature rise, within what the varying specific heat changes
    rise = SI(found.T_out, "K") - 300
    assert SI(found.w_in, "J/kg") == pytest.approx(1005*rise, rel=0.03)


def test_a_compressor_rated_from_its_outlet():
    start = dict(T=Quantity(27, "degC"), p=Quantity(100, "kPa"))
    rated = Compressor(AIR).inlet(**start).solve(pressure_ratio=8, T_out=Quantity(320, "degC"))
    assert 0.8 < rated.efficiency < 0.83
    again = Compressor(AIR).inlet(**start).solve(pressure_ratio=8, efficiency=rated.efficiency)
    assert SI(again.T_out, "K") == pytest.approx(593.15, abs=1e-6)
    by_enthalpy = Compressor(AIR).inlet(**start).solve(pressure_ratio=8, h_out=rated.h_out)
    assert by_enthalpy.efficiency == pytest.approx(rated.efficiency, rel=1e-12)
    # temperatures given in °C come back in °C
    assert f"{rated.T_out.units:~P}" == "°C" and f"{rated.T_out_s.units:~P}" == "°C"
    assert f"{compressor().T_out.units:~P}" == "K"
    with pytest.raises(ValueError, match="isentropic efficiency of"):
        Compressor(AIR).inlet(**start).solve(pressure_ratio=8, T_out=Quantity(200, "degC"))


def test_a_compressor_that_makes_no_sense():
    with pytest.raises(TypeError, match="as it enters first"):
        Compressor(R134A).solve(p_out=1e6, efficiency=0.8)
    with pytest.raises(TypeError, match="1 was given"):
        Compressor(R134A).inlet(p=2e5)
    with pytest.raises(TypeError, match="not q"):
        Compressor(R134A).inlet(p=2e5, q=1)
    with pytest.raises(ValueError, match="can't be found from"):
        Compressor(R134A).inlet(p=2e5, T=Quantity(-500, "K"))
    with pytest.raises(ValueError, match="must be in Pa"):
        Compressor(R134A).inlet(p=Quantity(2, "m"), x=1)
    ready = Compressor(R134A).inlet(p=2e5, x=1)
    with pytest.raises(TypeError, match="one of them"):
        ready.solve(efficiency=0.8)
    with pytest.raises(TypeError, match="one of them"):
        ready.solve(p_out=1e6, pressure_ratio=5, efficiency=0.8)
    with pytest.raises(TypeError, match="one of efficiency, T_out and h_out"):
        ready.solve(p_out=1e6)
    with pytest.raises(TypeError, match="one of efficiency, T_out and h_out"):
        ready.solve(p_out=1e6, efficiency=0.8, T_out=350.0)
    with pytest.raises(ValueError, match="raises the pressure"):
        ready.solve(p_out=1e5, efficiency=0.8)
    with pytest.raises(ValueError, match="above 0 and at most 1"):
        ready.solve(p_out=1e6, efficiency=1.2)
    with pytest.raises(RuntimeError, match="solve the compressor first"):
        ready.power
    with pytest.raises(AttributeError, match="needs the mass flow rate"):
        ready.solve(p_out=1e6, efficiency=0.8).power
    # plain numbers are in SI
    assert SI(ready.solve(p_out=1e6, efficiency=0.8).h_out, "J/kg") == pytest.approx(SI(compressor().h_out, "J/kg"), rel=1e-12)


# --------------------------------------------------------------------- pump

def pump(**more):
    return Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(p_out=Quantity(8, "MPa"), efficiency=0.85, **more)


def test_a_pump_by_hand_and_against_the_isentropic_lookup():
    found = pump(m_dot=Quantity(20, "kg/s"))
    v = WATER.v(p=Quantity(10, "kPa"), x=0)
    ideal = SI(v, "m^3/kg")*(8e6 - 10e3)
    assert SI(found.w_in_s, "J/kg") == pytest.approx(ideal, rel=1e-9)
    assert SI(found.w_in, "J/kg") == pytest.approx(ideal/0.85, rel=1e-9)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(found.h_in, "J/kg") + ideal/0.85, rel=1e-12)
    assert SI(found.power, "W") == pytest.approx(20*ideal/0.85, rel=1e-9)
    assert SI(found.head, "m") == pytest.approx(ideal/9.80665, rel=1e-9)
    assert SI(found.pressure_rise, "Pa") == pytest.approx(7.99e6) and SI(found.p_out, "Pa") == pytest.approx(8e6)
    # an incompressible liquid's isentropic work is within a part in a hundred of the looked-up one
    exact = SI(WATER.h(p=Quantity(8, "MPa"), s=found.s_in) - found.h_in, "J/kg")
    assert ideal == pytest.approx(exact, rel=0.005)
    # the library's formula gives the efficiency back
    assert float(F.pump_isentropic_efficiency(v=v, p_i=Quantity(10, "kPa"), p_e=Quantity(8, "MPa"), h_i=found.h_in,
                                              h_e=found.h_out)) == pytest.approx(0.85, rel=1e-6)
    assert SI(found.T_out, "K") > SI(found.T_in, "K") and SI(found.entropy_generated, "J/kg/K") > 0
    by_rise = Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(pressure_rise=Quantity(7.99, "MPa"), efficiency=0.85)
    assert SI(by_rise.h_out, "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
    by_volume = pump(V_dot=Quantity(20*SI(v, "m^3/kg"), "m^3/s"))
    assert SI(by_volume.power, "W") == pytest.approx(SI(found.power, "W"), rel=1e-9)
    assert [formula.id for formula in found.formulas] == ["pump_isentropic_efficiency", "steady_flow_energy", "pump_power"]


def test_a_pump_from_a_density():
    found = Pump(rho=Quantity(998, "kg/m^3")).solve(pressure_rise=Quantity(150, "kPa"), efficiency=0.7, V_dot=Quantity(12, "L/s"))
    assert SI(found.power, "W") == pytest.approx(0.012*150e3/0.7, rel=1e-12)
    assert SI(found.head, "m") == pytest.approx(150e3/(998*9.80665), rel=1e-12)
    by_formula = F.pump_power(rho=Quantity(998, "kg/m^3"), Vdot=Quantity(12, "L/s"), h_pump=found.head, eta=0.7)
    assert SI(found.power, "W") == pytest.approx(SI(by_formula, "W"), rel=1e-9)
    by_mass = Pump(rho=998.0).solve(pressure_rise=150e3, efficiency=0.7, m_dot=0.012*998)
    assert SI(by_mass.power, "W") == pytest.approx(SI(found.power, "W"), rel=1e-12)
    assert "Pump(rho=998 kg/m³)" == repr(found) and "head = 15.326 m" in found.table()
    for name in ("h_out", "T_out", "p_out", "s_out"):
        with pytest.raises(AttributeError, match="without a fluid"):
            getattr(found, name)
    with pytest.raises(TypeError, match="give pressure_rise"):
        Pump(rho=998.0).solve(p_out=1e5, efficiency=0.7)
    with pytest.raises(TypeError, match="with a fluid"):
        Pump(rho=998.0).inlet(T=300.0, p=1e5)
    with pytest.raises(TypeError, match="a fluid or a density"):
        Pump()
    with pytest.raises(TypeError, match="a fluid or a density"):
        Pump(WATER, rho=998.0)
    with pytest.raises(TypeError, match="not both"):
        Pump(rho=998.0).solve(pressure_rise=1e5, efficiency=0.7, m_dot=1.0, V_dot=0.001)
    with pytest.raises(ValueError, match="raises the pressure"):
        Pump(WATER).inlet(p=Quantity(1, "MPa"), T=Quantity(300, "K")).solve(p_out=Quantity(100, "kPa"), efficiency=0.8)
    with pytest.raises(TypeError, match="Pump\\(rho="):
        Pump(WATER).solve(p_out=1e6, efficiency=0.8)


# ---------------------------------------------------------------------- fan

def test_a_fan_by_its_energy_balance():
    found = Fan(rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1.006, "kJ/kg/K")).solve(
        pressure_rise=Quantity(500, "Pa"), efficiency=0.6, V_dot=Quantity(2, "m^3/s"))
    assert SI(found.air_power, "W") == pytest.approx(1000.0) and SI(found.power, "W") == pytest.approx(1000/0.6)
    assert SI(found.m_dot, "kg/s") == pytest.approx(2.4) and SI(found.w_in, "J/kg") == pytest.approx(1000/0.6/2.4)
    # all of the power warms the air
    assert SI(found.temperature_rise, "delta_degC") == pytest.approx(SI(found.power, "W")/(2.4*1006), rel=1e-12)
    by_mass = Fan(rho=1.2, c_p=1006.0).solve(pressure_rise=500.0, efficiency=0.6, m_dot=2.4)
    assert SI(by_mass.power, "W") == pytest.approx(SI(found.power, "W"), rel=1e-12)
    assert SI(by_mass.V_dot, "m^3/s") == pytest.approx(2.0)
    assert [formula.id for formula in found.formulas] == ["pumping_power", "fan_temperature_rise"]
    plain = Fan(rho=1.2).solve(pressure_rise=500.0, efficiency=0.6, V_dot=2.0)
    assert [formula.id for formula in plain.formulas] == ["pumping_power"]
    with pytest.raises(AttributeError, match="needs the specific heat"):
        plain.temperature_rise
    with pytest.raises(TypeError, match="one of them"):
        Fan(rho=1.2).solve(pressure_rise=500.0, efficiency=0.6)
    with pytest.raises(ValueError, match="above 0 and at most 1"):
        Fan(rho=1.2).solve(pressure_rise=500.0, efficiency=0.0, V_dot=2.0)
    with pytest.raises(ValueError, match="must be positive"):
        Fan(rho=1.2).solve(pressure_rise=-5.0, efficiency=0.6, V_dot=2.0)
    assert "temperature rise" in found.table() and "temperature rise" not in plain.table()


# -------------------------------------------------------------------- valve

def test_a_valve_flashes_a_saturated_liquid():
    found = Valve(R134A).inlet(p=Quantity(1, "MPa"), x=0).solve(p_out=Quantity(200, "kPa"))
    low = Quantity(200, "kPa")
    h_f, h_g = R134A.h(p=low, x=0), R134A.h(p=low, x=1)
    assert SI(found.h_out, "J/kg") == SI(found.h_in, "J/kg")
    assert found.x_out == pytest.approx(SI(found.h_in - h_f, "J/kg")/SI(h_g - h_f, "J/kg"), rel=1e-6)
    assert SI(found.T_out, "K") == pytest.approx(SI(R134A.T(p=low, x=1), "K"), abs=1e-6)
    assert SI(found.temperature_change, "delta_degC") == pytest.approx(SI(found.T_out, "K") - SI(found.T_in, "K"))
    assert SI(found.temperature_change, "delta_degC") < -40 and SI(found.entropy_generated, "J/kg/K") > 0
    assert SI(found.pressure_drop, "kPa") == pytest.approx(800.0)
    by_drop = Valve(R134A).inlet(p=Quantity(1, "MPa"), x=0).solve(pressure_drop=Quantity(800, "kPa"))
    assert by_drop.x_out == pytest.approx(found.x_out, rel=1e-9)
    assert [formula.id for formula in found.formulas] == ["throttling_valve"]
    assert SI(F.throttling_valve(h_i=found.h_in), "J/kg") == pytest.approx(SI(found.h_out, "J/kg"))


def test_an_ideal_gas_leaves_a_valve_at_the_temperature_it_entered_at():
    found = Valve(AIR).inlet(T=Quantity(300, "K"), p=Quantity(500, "kPa")).solve(p_out=Quantity(200, "kPa"))
    assert SI(found.T_out, "K") == pytest.approx(300.0, abs=1e-8) and found.x_out is None
    # its entropy rises by R ln(p_in/p_out)
    import math
    assert SI(found.entropy_generated, "J/kg/K") == pytest.approx(287.0*math.log(2.5), rel=2e-3)
    assert "quality" not in found.table()
    with pytest.raises(ValueError, match="lowers the pressure"):
        Valve(AIR).inlet(T=300.0, p=5e5).solve(p_out=6e5)
    with pytest.raises(ValueError, match="lowers the pressure"):
        Valve(AIR).inlet(T=300.0, p=5e5).solve(pressure_drop=6e5)
    with pytest.raises(TypeError, match="one of them"):
        Valve(AIR).inlet(T=300.0, p=5e5).solve()


# ------------------------------------------------------- with the other tools

def test_a_compressors_outlet_is_a_condensers_inlet():
    """A refrigerator's high side: the compressor's outlet goes into a
    condenser as its hot stream, and the valve takes saturated liquid at
    the same pressure down to the evaporator's"""
    found = compressor(m_dot=Quantity(0.05, "kg/s"))
    condenser = kj.exchangers.HeatExchanger("counterflow")
    hot = condenser.stream("hot", fluid=R134A, m_dot=Quantity(0.05, "kg/s"), p=found.p_out, h_in=found.h_out, x_out=0)
    condenser.stream("cold", fluid=WATER, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    condenser.solve()
    assert SI(hot.T_in, "K") == pytest.approx(SI(found.T_out, "K"), abs=1e-6)
    valve = Valve(R134A).inlet(p=found.p_out, h=hot.h_out).solve(p_out=found.p_in)
    # around the cycle: what the evaporator takes in is the condenser's heat less the compressor's work
    evaporator = 0.05*SI(found.h_in - valve.h_out, "J/kg")
    assert evaporator == pytest.approx(SI(condenser.q, "W") - SI(found.power, "W"), rel=1e-6)
    assert 2 < evaporator/SI(found.power, "W") < 5


def test_a_passages_pressure_drop_is_a_pumps_pressure_rise():
    passage = kj.exchangers.Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=20, passes=2)
    passage.solve(m_dot=Quantity(4, "kg/s"), rho=Quantity(990, "kg/m^3"), mu=Quantity(6e-4, "Pa*s"))
    found = Pump(rho=Quantity(990, "kg/m^3")).solve(pressure_rise=passage.pressure_drop, efficiency=0.7, m_dot=Quantity(4, "kg/s"))
    assert SI(found.power, "W") == pytest.approx(SI(passage.pumping_power, "W")/0.7, rel=1e-9)


# ------------------------------------------------------------------- showing

def test_the_steps_reach_each_devices_answer():
    found = compressor(m_dot=Quantity(0.05, "kg/s"))
    steps = found.steps()
    shown = steps.markdown()
    assert SI(steps.values["h_e"], "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
    assert SI(steps.values["T_e"], "K") == pytest.approx(SI(found.T_out, "K"), rel=1e-12)
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power, "W"), rel=1e-12)
    assert r"\eta_{c}" in shown and r"h_{e,s}" in shown and "isentropic compression" in shown
    rated = Compressor(AIR).inlet(T=Quantity(27, "degC"), p=Quantity(100, "kPa")).solve(pressure_ratio=8, T_out=Quantity(320, "degC"))
    steps = rated.steps()
    steps.markdown()
    assert float(steps.values["eta_c"]) == pytest.approx(rated.efficiency, rel=1e-9)
    assert SI(steps.values["p_e"], "kPa") == pytest.approx(800.0)
    by_enthalpy = Compressor(AIR).inlet(T=Quantity(27, "degC"), p=Quantity(100, "kPa")).solve(pressure_ratio=8, h_out=rated.h_out)
    steps = by_enthalpy.steps()
    steps.markdown()
    assert SI(steps.values["T_e"], "K") == pytest.approx(593.15, abs=1e-6)

    found = pump(m_dot=Quantity(20, "kg/s"))
    steps = found.steps()
    shown = steps.markdown()
    assert SI(steps.values["h_e"], "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
    assert SI(steps.values["H"], "m") == pytest.approx(SI(found.head, "m"), rel=1e-12)
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power, "W"), rel=1e-12) and r"\eta_{p}" in shown
    found = Pump(rho=Quantity(998, "kg/m^3")).solve(pressure_rise=Quantity(150, "kPa"), efficiency=0.7, V_dot=Quantity(12, "L/s"))
    steps = found.steps()
    steps.markdown()
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power, "W"), rel=1e-9)
    by_rise = Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(pressure_rise=Quantity(7.99, "MPa"), efficiency=0.85)
    steps = by_rise.steps()
    steps.markdown()
    assert SI(steps.values["p_e"], "Pa") == pytest.approx(8e6) and "Wdot_in" not in steps.values

    found = Fan(rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1.006, "kJ/kg/K")).solve(
        pressure_rise=Quantity(500, "Pa"), efficiency=0.6, m_dot=Quantity(2.4, "kg/s"))
    steps = found.steps()
    steps.markdown()
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power, "W"), rel=1e-12)
    assert SI(steps.values["Delta_T"], "K") == pytest.approx(SI(found.temperature_rise, "delta_degC"), rel=1e-12)

    found = Valve(R134A).inlet(p=Quantity(1, "MPa"), x=0).solve(pressure_drop=Quantity(800, "kPa"))
    steps = found.steps()
    shown = steps.markdown()
    assert float(steps.values["x_e"]) == pytest.approx(found.x_out, rel=1e-9)
    assert SI(steps.values["s_gen"], "J/kg/K") == pytest.approx(SI(found.entropy_generated, "J/kg/K"), rel=1e-9)
    assert SI(steps.values["T_e"], "K") == pytest.approx(SI(found.T_out, "K"), rel=1e-12) and "enthalpy stays the same" in shown
    gas = Valve(AIR).inlet(T=Quantity(300, "K"), p=Quantity(500, "kPa")).solve(p_out=Quantity(200, "kPa"))
    steps = gas.steps()
    steps.markdown()
    assert "x_e" not in steps.values


def test_a_line_of_a_cell_that_ends_in_a_solved_device_shows_its_steps(caplog):
    found = compressor(m_dot=Quantity(0.05, "kg/s"))
    with caplog.at_level(logging.WARNING):
        whole = _Lines(None, namespace=dict(compressor=found), input_string="compressor", execute=True).cell_output
        brief = _Lines(None, namespace=dict(compressor=found), input_string="compressor  #[show=r]", execute=True).cell_output
    assert not caplog.records
    assert whole == found.steps().markdown() and r"\frac" in whole
    assert "h_{e}" in brief and len(brief) < len(whole)
    assert repr(found) == "Compressor(R134a)" and found.table().startswith("Compressor(R134a)\ninlet = 200 kPa")
    assert "<caption>Compressor(R134a)</caption>" in found._repr_html_() and Compressor(R134A)._repr_html_() is None


def test_the_devices_are_reached_from_kj_and_their_formulas_have_figures():
    assert kj.devices.Compressor is Compressor and kj.devices.Valve is Valve
    for name, figure, device in (("throttling_valve", "throttling_valve", "valve"), ("fan_temperature_rise", "fan_in_duct", "fan")):
        formula = getattr(F, name)
        assert formula.id == name and formula.figures[0].file == f"figures/{figure}.svg" and device in str(formula.applies_to)
    assert SI(F.fan_temperature_rise(Delta_p=Quantity(1, "kPa"), rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1006, "J/kg/K"), eta=0.8),
              "K") == pytest.approx(1.0, rel=0.05)
