"""
kj.devices: a compressor, a turbine, a pump, a fan, a nozzle, a diffuser
and a throttling valve, from the efficiencies they are given.

Each is checked against the same lines worked by hand with the property
lookups, against a closed form where there is one (an ideal gas with
constant specific heats, an incompressible liquid), and by its energy
balance. The steps of each reach the device's own answers. A pump looks
its isentropic outlet up unless it is told, by its call, a cell, a notebook
or a course's profile, to take its liquid as incompressible.
"""

import logging
import math
import warnings

import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule import formulas as F
from kilojoule._params import params
from kilojoule.devices import Compressor, Diffuser, Fan, Nozzle, Pump, Turbine, Valve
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
    assert SI(found.power_in, "W") == pytest.approx(0.05*SI(h_2 - h_1, "J/kg"), rel=1e-12)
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
        Compressor(R134A).solve(p_out=Quantity(1e6, "Pa"), efficiency=0.8)
    with pytest.raises(TypeError, match="1 was given"):
        Compressor(R134A).inlet(p=Quantity(2e5, "Pa"))
    with pytest.raises(TypeError, match="not q"):
        Compressor(R134A).inlet(p=Quantity(2e5, "Pa"), q=Quantity(1, "W"))
    with pytest.raises(ValueError, match="can't be found from"):
        Compressor(R134A).inlet(p=Quantity(2e5, "Pa"), T=Quantity(-500, "K"))
    with pytest.raises(ValueError, match="must be in Pa"):
        Compressor(R134A).inlet(p=Quantity(2, "m"), x=1)
    ready = Compressor(R134A).inlet(p=Quantity(2e5, "Pa"), x=1)
    with pytest.raises(TypeError, match="one of them"):
        ready.solve(efficiency=0.8)
    with pytest.raises(TypeError, match="one of them"):
        ready.solve(p_out=Quantity(1e6, "Pa"), pressure_ratio=5, efficiency=0.8)
    with pytest.raises(TypeError, match="one of efficiency, T_out and h_out"):
        ready.solve(p_out=Quantity(1e6, "Pa"))
    with pytest.raises(TypeError, match="one of efficiency, T_out and h_out"):
        ready.solve(p_out=Quantity(1e6, "Pa"), efficiency=0.8, T_out=Quantity(350.0, "K"))
    with pytest.raises(ValueError, match="raises the pressure"):
        ready.solve(p_out=Quantity(1e5, "Pa"), efficiency=0.8)
    with pytest.raises(ValueError, match="above 0 and at most 1"):
        ready.solve(p_out=Quantity(1e6, "Pa"), efficiency=1.2)
    with pytest.raises(RuntimeError, match="solve the compressor first"):
        ready.power_in
    with pytest.raises(AttributeError, match="needs the mass flow rate"):
        ready.solve(p_out=Quantity(1e6, "Pa"), efficiency=0.8).power_in
    # a pressure in other units is the same pressure
    assert SI(ready.solve(p_out=Quantity(1e6, "Pa"), efficiency=0.8).h_out, "J/kg") == pytest.approx(SI(compressor().h_out, "J/kg"), rel=1e-12)


# --------------------------------------------------------------------- pump

def pump(**more):
    return Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(p_out=Quantity(8, "MPa"), efficiency=0.85, **more)


def test_a_pump_looks_its_isentropic_outlet_up():
    found = pump(m_dot=Quantity(20, "kg/s"))
    h_1, s_1 = WATER.h(p=Quantity(10, "kPa"), x=0), WATER.s(p=Quantity(10, "kPa"), x=0)
    ideal = SI(WATER.h(p=Quantity(8, "MPa"), s=s_1) - h_1, "J/kg")
    assert found.incompressible is False
    assert SI(found.w_in_s, "J/kg") == pytest.approx(ideal, rel=1e-12)
    assert SI(found.w_in, "J/kg") == pytest.approx(ideal/0.85, rel=1e-12)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(h_1, "J/kg") + ideal/0.85, rel=1e-12)
    assert SI(found.power_in, "W") == pytest.approx(20*ideal/0.85, rel=1e-12)
    v = WATER.v(p=Quantity(10, "kPa"), x=0)
    assert SI(found.head, "m") == pytest.approx(SI(v, "m^3/kg")*7.99e6/9.80665, rel=1e-9)
    assert SI(found.pressure_rise, "Pa") == pytest.approx(7.99e6) and SI(found.p_out, "Pa") == pytest.approx(8e6)
    # the efficiency has a compressor's form, and the library's formula gives it back
    assert float(F.compressor_isentropic_efficiency(h_e_s=WATER.h(p=Quantity(8, "MPa"), s=s_1), h_i=h_1,
                                                    h_e=found.h_out)) == pytest.approx(0.85, rel=1e-9)
    assert SI(found.T_out, "K") > SI(found.T_in, "K") and SI(found.entropy_generated, "J/kg/K") > 0
    by_rise = Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(pressure_rise=Quantity(7.99, "MPa"), efficiency=0.85)
    assert SI(by_rise.h_out, "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-8)
    by_volume = pump(V_dot=Quantity(20*SI(v, "m^3/kg"), "m^3/s"))
    assert SI(by_volume.power_in, "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-9)
    assert [formula.id for formula in found.formulas] == ["compressor_isentropic_efficiency", "steady_flow_energy"]
    assert "isentropic work = looked up" in found.table()
    # an isentropic pump keeps the entropy
    ideal_pump = Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(p_out=Quantity(8, "MPa"), efficiency=1.0)
    assert SI(ideal_pump.s_out, "J/kg/K") == pytest.approx(SI(ideal_pump.s_in, "J/kg/K"), rel=1e-7)


def test_a_pump_told_to_takes_its_liquid_as_incompressible():
    found = pump(m_dot=Quantity(20, "kg/s"), incompressible=True)
    v = WATER.v(p=Quantity(10, "kPa"), x=0)
    ideal = SI(v, "m^3/kg")*(8e6 - 10e3)
    assert found.incompressible is True
    assert SI(found.w_in_s, "J/kg") == pytest.approx(ideal, rel=1e-9)
    assert SI(found.w_in, "J/kg") == pytest.approx(ideal/0.85, rel=1e-9)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(found.h_in, "J/kg") + ideal/0.85, rel=1e-12)
    # within a part in a hundred of the looked-up one, and not the same
    exact = pump(m_dot=Quantity(20, "kg/s"))
    assert SI(found.w_in, "J/kg") == pytest.approx(SI(exact.w_in, "J/kg"), rel=0.005)
    assert SI(found.w_in, "J/kg") != pytest.approx(SI(exact.w_in, "J/kg"), rel=1e-6)
    # the library's formula gives the efficiency back
    assert float(F.pump_isentropic_efficiency(v=v, p_i=Quantity(10, "kPa"), p_e=Quantity(8, "MPa"), h_i=found.h_in,
                                              h_e=found.h_out)) == pytest.approx(0.85, rel=1e-6)
    assert [formula.id for formula in found.formulas] == ["pump_isentropic_efficiency", "steady_flow_energy"]
    by_volume = pump(V_dot=Quantity(20*SI(v, "m^3/kg"), "m^3/s"), incompressible=True)
    assert [formula.id for formula in by_volume.formulas][-1] == "pump_power"
    assert "isentropic work = the liquid as incompressible" in found.table()
    # said when the pump is made, and said otherwise for one solution
    made = Pump(WATER, incompressible=True).inlet(p=Quantity(10, "kPa"), x=0)
    assert made.solve(p_out=Quantity(8, "MPa"), efficiency=0.85).incompressible is True
    assert made.solve(p_out=Quantity(8, "MPa"), efficiency=0.85, incompressible=False).incompressible is False


def test_the_setting_says_it_for_a_notebook_and_a_call_says_otherwise():
    ready = lambda **made: Pump(WATER, **made).inlet(p=Quantity(10, "kPa"), x=0)    # noqa: E731
    solve = dict(p_out=Quantity(8, "MPa"), efficiency=0.85)
    assert params["devices.incompressible"] is False
    with params.context({"devices.incompressible": True}):
        assert ready().solve(**solve).incompressible is True
        assert ready(incompressible=False).solve(**solve).incompressible is False
        assert ready().solve(**solve, incompressible=False).incompressible is False
    with params.context(devices={"incompressible": True}):
        assert ready().solve(**solve).incompressible is True
    assert ready().solve(**solve).incompressible is False
    with pytest.raises(ValueError):
        params["devices.incompressible"] = "sometimes"
    # it changes values, so a settings file takes it in a profile only
    from kilojoule._params import PROFILE_ONLY_SECTIONS
    from kilojoule._setup import _PROFILE_KEYS

    assert "devices" in PROFILE_ONLY_SECTIONS and "devices" in _PROFILE_KEYS
    # a compressor and a turbine always look theirs up
    with params.context({"devices.incompressible": True}):
        assert SI(compressor().h_out, "J/kg") == pytest.approx(SI(compressor().h_out_s, "J/kg") + 0.25*SI(
            compressor().w_in_s, "J/kg"), rel=1e-9)


def test_setup_and_a_courses_profile_take_the_setting(tmp_path, monkeypatch):
    import kilojoule
    from kilojoule import setup

    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    try:
        setup("thermo", devices={"incompressible": True}, quiet=True)
        assert params["devices.incompressible"] is True
        setup("thermo", quiet=True)
        assert params["devices.incompressible"] is False
        (tmp_path / "kilojoule.toml").write_text(
            '[profiles.me321]\npreset = "thermo"\n[profiles.me321.devices]\nincompressible = true\n', encoding="utf-8")
        setup(profile="me321", quiet=True)
        assert params["devices.incompressible"] is True
        assert pump().incompressible is True
        setup(profile="me321", devices={"incompressible": False}, quiet=True)      # an argument wins over the profile
        assert params["devices.incompressible"] is False
        with pytest.raises(kilojoule.ParameterError):
            setup("thermo", devices={"incompressable": True}, quiet=True)
    finally:
        params.reset(user_file=False)
        kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")


def test_a_cells_flag_says_it_for_the_cell():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    from kilojoule._showcalc import unknowns
    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    try:
        found = Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0)
        shell.user_ns.update(found=found, Quantity=Quantity)
        line = "found.solve(p_out=Quantity(8, 'MPa'), efficiency=0.85)"
        for flags, setting, expected in (("", False, False), ("--incompressible", False, True),
                                         ("--no-incompressible", True, False), ("", True, True)):
            with params.context({"devices.incompressible": setting}), capture_output() as captured:
                shell.run_cell(f"%%kilojoule {flags}\n{line}").raise_error()
                assert params["devices.incompressible"] is setting          # put back after the cell
            assert found.incompressible is expected, flags
            # the cell shows the pump's steps, by the way it was solved
            shown = "".join(output.data.get("text/markdown", "") for output in captured.outputs)
            assert "v_{i}" in shown and ("h_{e,s}" in shown) is not expected
    finally:
        unknowns.reset()
        InteractiveShell.clear_instance()


def test_a_fluid_without_the_lookup_falls_back_and_says_so():
    class NoEntropy:
        """Water, without lookups from the entropy"""
        def __getattr__(self, name):
            lookup = getattr(WATER, name)

            def without(**given):
                if "s" in given:
                    raise ValueError("no lookup from s")
                return lookup(**given)
            return without

    solve = dict(p_out=Quantity(8, "MPa"), efficiency=0.85)
    with pytest.warns(RuntimeWarning, match="taken as\\s+incompressible"):
        found = Pump(NoEntropy()).inlet(p=Quantity(10, "kPa"), h=WATER.h(p=Quantity(10, "kPa"), x=0)).solve(**solve)
    assert found.incompressible is True
    assert SI(found.w_in, "J/kg") == pytest.approx(SI(pump(incompressible=True).w_in, "J/kg"), rel=1e-6)
    # asked for the lookup by name, it raises what the lookup did
    with pytest.raises(ValueError, match="can't be found"):
        Pump(NoEntropy()).inlet(p=Quantity(10, "kPa"), h=WATER.h(p=Quantity(10, "kPa"), x=0)).solve(
            **solve, incompressible=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pump().incompressible is False


def test_a_pump_from_a_density():
    found = Pump(rho=Quantity(998, "kg/m^3")).solve(pressure_rise=Quantity(150, "kPa"), efficiency=0.7, V_dot=Quantity(12, "L/s"))
    assert SI(found.power_in, "W") == pytest.approx(0.012*150e3/0.7, rel=1e-12)
    assert SI(found.head, "m") == pytest.approx(150e3/(998*9.80665), rel=1e-12)
    by_formula = F.pump_power(rho=Quantity(998, "kg/m^3"), Vdot=Quantity(12, "L/s"), h_pump=found.head, eta=0.7)
    assert SI(found.power_in, "W") == pytest.approx(SI(by_formula, "W"), rel=1e-9)
    by_mass = Pump(rho=Quantity(998.0, "kg/m^3")).solve(pressure_rise=Quantity(150e3, "Pa"), efficiency=0.7, m_dot=Quantity(0.012*998, "kg/s"))
    assert SI(by_mass.power_in, "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-12)
    assert "Pump(rho=998 kg/m³)" == repr(found) and "head = 15.326 m" in found.table()
    for name in ("h_out", "T_out", "p_out", "s_out"):
        with pytest.raises(AttributeError, match="without a fluid"):
            getattr(found, name)
    with pytest.raises(TypeError, match="give pressure_rise"):
        Pump(rho=Quantity(998.0, "kg/m^3")).solve(p_out=Quantity(1e5, "Pa"), efficiency=0.7)
    # it has no properties to look up, whatever the setting says
    assert found.incompressible is True and [formula.id for formula in found.formulas][-1] == "pump_power"
    with pytest.raises(TypeError, match="no properties to look up"):
        Pump(rho=Quantity(998.0, "kg/m^3"), incompressible=False)
    with pytest.raises(TypeError, match="no properties to look up"):
        Pump(rho=Quantity(998.0, "kg/m^3")).solve(pressure_rise=Quantity(1e5, "Pa"), efficiency=0.7, incompressible=False)
    with pytest.raises(TypeError, match="with a fluid"):
        Pump(rho=Quantity(998.0, "kg/m^3")).inlet(T=Quantity(300.0, "K"), p=Quantity(1e5, "Pa"))
    with pytest.raises(TypeError, match="a fluid or a density"):
        Pump()
    with pytest.raises(TypeError, match="a fluid or a density"):
        Pump(WATER, rho=Quantity(998.0, "kg/m^3"))
    with pytest.raises(TypeError, match="not both"):
        Pump(rho=Quantity(998.0, "kg/m^3")).solve(pressure_rise=Quantity(1e5, "Pa"), efficiency=0.7, m_dot=Quantity(1.0, "kg/s"), V_dot=Quantity(0.001, "m^3/s"))
    with pytest.raises(ValueError, match="raises the pressure"):
        Pump(WATER).inlet(p=Quantity(1, "MPa"), T=Quantity(300, "K")).solve(p_out=Quantity(100, "kPa"), efficiency=0.8)
    with pytest.raises(TypeError, match="Pump\\(rho="):
        Pump(WATER).solve(p_out=Quantity(1e6, "Pa"), efficiency=0.8)


# ------------------------------------------------------------------ turbine

def turbine(**more):
    found = Turbine(WATER).inlet(T=Quantity(450, "degC"), p=Quantity(8, "MPa"))
    return found.solve(p_out=Quantity(10, "kPa"), **({"efficiency": 0.87} if not more or set(more) == {"m_dot"} else {}), **more)


def test_a_steam_turbine_by_hand():
    found = turbine(m_dot=Quantity(20, "kg/s"))
    p_1, p_2, T_1 = Quantity(8, "MPa"), Quantity(10, "kPa"), Quantity(450, "degC")
    h_1, s_1 = WATER.h(T=T_1, p=p_1), WATER.s(T=T_1, p=p_1)
    h_2s = WATER.h(p=p_2, s=s_1)
    h_2 = h_1 - 0.87*(h_1 - h_2s)
    assert SI(found.h_out_s, "J/kg") == pytest.approx(SI(h_2s, "J/kg"), rel=1e-12)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(h_2, "J/kg"), rel=1e-12)
    assert SI(found.w_out, "J/kg") == pytest.approx(SI(h_1 - h_2, "J/kg"), rel=1e-12)
    assert SI(found.w_out_s, "J/kg") == pytest.approx(SI(found.w_out, "J/kg")/0.87, rel=1e-12)
    assert SI(found.power_out, "W") == pytest.approx(20*SI(h_1 - h_2, "J/kg"), rel=1e-12)
    # it leaves wet: the quality from the saturated liquid's and vapor's enthalpies
    h_f, h_g = WATER.h(p=p_2, x=0), WATER.h(p=p_2, x=1)
    assert found.x_out == pytest.approx(SI(h_2 - h_f, "J/kg")/SI(h_g - h_f, "J/kg"), rel=1e-6) and 0.8 < found.x_out < 0.95
    assert SI(found.T_out, "K") == pytest.approx(SI(WATER.T(p=p_2, x=1), "K"), abs=1e-6)
    assert f"{found.T_out.units:~P}" == "°C" and found.pressure_ratio == pytest.approx(800.0)
    assert SI(found.entropy_generated, "J/kg/K") > 0
    assert float(F.turbine_isentropic_efficiency(h_i=found.h_in, h_e=found.h_out, h_e_s=found.h_out_s)) == pytest.approx(0.87)
    assert [formula.id for formula in found.formulas] == ["turbine_isentropic_efficiency", "steady_flow_energy"]
    ideal = Turbine(WATER).inlet(T=T_1, p=p_1).solve(p_out=p_2, efficiency=1.0)
    assert SI(ideal.s_out, "J/kg/K") == pytest.approx(SI(ideal.s_in, "J/kg/K"), rel=1e-9)
    assert SI(ideal.w_out, "J/kg") > SI(found.w_out, "J/kg")
    assert "quality at the outlet" in found.table() and "power_out = " in found.table()


def test_a_turbine_rated_from_its_outlet():
    found = turbine()
    by_quality = turbine(x_out=found.x_out)
    assert by_quality.efficiency == pytest.approx(0.87, rel=1e-6)
    by_enthalpy = turbine(h_out=found.h_out)
    assert by_enthalpy.efficiency == pytest.approx(0.87, rel=1e-9)
    gas = Turbine(AIR).inlet(T=Quantity(1200, "K"), p=Quantity(800, "kPa"))
    rated = gas.solve(pressure_ratio=8, T_out=Quantity(780, "K"))
    assert 0.8 < rated.efficiency < 0.95 and rated.x_out is None and SI(rated.p_out, "kPa") == pytest.approx(100.0)
    # an ideal gas with constant specific heats: T (1/r_p)^((k-1)/k), with k for hot air
    assert SI(rated.T_out_s, "K") == pytest.approx(1200*8**(-0.33/1.33), rel=0.02)
    again = Turbine(AIR).inlet(T=Quantity(1200, "K"), p=Quantity(800, "kPa")).solve(pressure_ratio=8, efficiency=rated.efficiency)
    assert SI(again.T_out, "K") == pytest.approx(780.0, abs=1e-6)
    with pytest.raises(ValueError, match="isentropic efficiency of"):
        gas.solve(pressure_ratio=8, T_out=Quantity(600, "K"))
    with pytest.raises(ValueError, match="lowers the pressure"):
        gas.solve(p_out=Quantity(900, "kPa"), efficiency=0.9)
    with pytest.raises(TypeError, match="one of efficiency, T_out, h_out and x_out"):
        gas.solve(pressure_ratio=8)
    with pytest.raises(TypeError, match="one of them"):
        gas.solve(efficiency=0.9)
    with pytest.raises(AttributeError, match="needs the mass flow rate"):
        gas.solve(pressure_ratio=8, efficiency=0.9).power_out


# ------------------------------------------------------- nozzle and diffuser

def test_a_nozzle_turns_enthalpy_into_kinetic_energy():
    start = dict(T=Quantity(500, "K"), p=Quantity(300, "kPa"))
    found = Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), efficiency=0.95, V_in=Quantity(30, "m/s"),
                                             m_dot=Quantity(2, "kg/s"))
    # the energy balance: h + V²/2 is the same at both ends
    assert SI(found.h_in, "J/kg") + 30**2/2 == pytest.approx(SI(found.h_out, "J/kg") + SI(found.V_out, "m/s")**2/2, rel=1e-12)
    h_s = AIR.h(p=Quantity(200, "kPa"), s=found.s_in)
    assert SI(found.h_in - found.h_out, "J/kg") == pytest.approx(0.95*SI(found.h_in - h_s, "J/kg"), rel=1e-12)
    assert SI(found.V_out_s, "m/s") == pytest.approx(math.sqrt(30**2 + 2*SI(found.h_in - h_s, "J/kg")), rel=1e-12)
    assert SI(found.V_out, "m/s") < SI(found.V_out_s, "m/s") and SI(found.T_out, "K") < 500
    # the outlet's area carries the flow
    v = AIR.v(h=found.h_out, p=Quantity(200, "kPa"))
    assert SI(found.A_out, "m^2") == pytest.approx(2*SI(v, "m^3/kg")/SI(found.V_out, "m/s"), rel=1e-9)
    assert SI(found.V_out, "m/s") == pytest.approx(SI(F.nozzle_exit_velocity(Vel_i=Quantity(30, "m/s"), h_i=found.h_in,
                                                                             h_e=found.h_out), "m/s"), rel=1e-9)
    assert [formula.id for formula in found.formulas] == ["nozzle_isentropic_efficiency", "nozzle_exit_velocity"]
    # from rest, isentropic, against an ideal gas with constant specific heats
    ideal = Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), efficiency=1.0)
    constant = math.sqrt(2*1005*500*(1 - (200/300)**(0.4/1.4)))
    assert SI(ideal.V_out, "m/s") == pytest.approx(constant, rel=0.02) and SI(ideal.V_in, "m/s") == 0
    assert SI(ideal.s_out, "J/kg/K") == pytest.approx(SI(ideal.s_in, "J/kg/K"), rel=1e-9)
    # rated from a measured velocity
    rated = Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), V_out=found.V_out, V_in=Quantity(30, "m/s"))
    assert rated.efficiency == pytest.approx(0.95, rel=1e-9)
    with pytest.raises(ValueError, match="isentropic efficiency of"):
        Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), V_out=Quantity(500, "m/s"))
    with pytest.raises(ValueError, match="lowers the pressure"):
        Nozzle(AIR).inlet(**start).solve(p_out=Quantity(400, "kPa"), efficiency=0.9)
    with pytest.raises(TypeError, match="one of them"):
        Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"))
    with pytest.raises(ValueError, match="can't be negative"):
        Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), efficiency=0.9, V_in=Quantity(-5, "m/s"))
    with pytest.raises(AttributeError, match="needs the mass flow rate"):
        ideal.A_out
    # steam that leaves wet has a quality
    wet = Nozzle(WATER).inlet(p=Quantity(200, "kPa"), x=1).solve(p_out=Quantity(100, "kPa"), efficiency=0.9)
    assert 0.9 < wet.x_out < 1 and "quality at the outlet" in wet.table()


def test_a_diffuser_turns_kinetic_energy_into_pressure():
    start = dict(T=Quantity(250, "K"), p=Quantity(60, "kPa"))
    found = Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), efficiency=0.9)
    assert SI(found.h_out, "J/kg") == pytest.approx(SI(found.h_in, "J/kg") + 220**2/2, rel=1e-12)
    # an isentropic diffuser, against an ideal gas with constant specific heats
    T_0 = 250 + 220**2/(2*1005)
    assert SI(found.T_out, "K") == pytest.approx(T_0, rel=1e-3)
    assert SI(found.p_out_s, "kPa") == pytest.approx(60*(T_0/250)**3.5, rel=2e-3)
    ideal = Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), efficiency=1.0)
    assert SI(ideal.p_out, "Pa") == pytest.approx(SI(found.p_out_s, "Pa"), rel=1e-9)
    assert SI(ideal.s_out, "J/kg/K") == pytest.approx(SI(ideal.s_in, "J/kg/K"), abs=1e-6)
    # losses cost pressure, not temperature
    assert SI(found.p_in, "Pa") < SI(found.p_out, "Pa") < SI(ideal.p_out, "Pa")
    assert SI(found.T_out, "K") == pytest.approx(SI(ideal.T_out, "K"), rel=1e-12) and SI(found.entropy_generated, "J/kg/K") > 0
    assert SI(found.pressure_rise, "Pa") == pytest.approx(SI(found.p_out, "Pa") - 60e3)
    h_s = AIR.h(p=found.p_out, s=found.s_in)
    assert float(F.diffuser_isentropic_efficiency(h_e_s=h_s, h_i=found.h_in, h_e=found.h_out)) == pytest.approx(0.9, rel=1e-6)
    # rated from a measured pressure, and with the fluid still moving at the outlet
    rated = Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), p_out=found.p_out)
    assert rated.efficiency == pytest.approx(0.9, rel=1e-6)
    moving = Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), V_out=Quantity(60, "m/s"), efficiency=0.9)
    assert SI(moving.h_out, "J/kg") == pytest.approx(SI(found.h_in, "J/kg") + (220**2 - 60**2)/2, rel=1e-12)
    assert SI(moving.p_out, "Pa") < SI(found.p_out, "Pa") and SI(moving.V_out, "m/s") == 60
    assert [formula.id for formula in found.formulas] == ["diffuser_isentropic_efficiency", "steady_flow_energy"]
    with pytest.raises(ValueError, match="isentropic diffuser"):
        Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), p_out=Quantity(90, "kPa"))
    with pytest.raises(ValueError, match="raises the pressure"):
        Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), p_out=Quantity(50, "kPa"))
    with pytest.raises(ValueError, match="slows the fluid"):
        Diffuser(AIR).inlet(**start).solve(V_in=Quantity(50, "m/s"), V_out=Quantity(60, "m/s"), efficiency=0.9)
    with pytest.raises(TypeError, match="one of them"):
        Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"))


def test_the_steps_of_a_turbine_a_nozzle_and_a_diffuser_reach_their_answers():
    found = turbine(m_dot=Quantity(20, "kg/s"))
    steps = found.steps()
    shown = steps.markdown()
    assert SI(steps.values["h_e"], "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
    assert float(steps.values["x_e"]) == pytest.approx(found.x_out, rel=1e-9)
    assert SI(steps.values["Wdot_out"], "W") == pytest.approx(SI(found.power_out, "W"), rel=1e-12) and r"\eta_{t}" in shown
    for rated in (turbine(x_out=found.x_out), turbine(h_out=found.h_out)):
        steps = rated.steps()
        steps.markdown()
        assert float(steps.values["eta_t"]) == pytest.approx(rated.efficiency, rel=1e-9)
    gas = Turbine(AIR).inlet(T=Quantity(1200, "K"), p=Quantity(800, "kPa")).solve(pressure_ratio=8, T_out=Quantity(780, "K"))
    steps = gas.steps()
    steps.markdown()
    assert float(steps.values["eta_t"]) == pytest.approx(gas.efficiency, rel=1e-9) and "x_e" not in steps.values
    assert SI(steps.values["p_e"], "kPa") == pytest.approx(100.0)

    start = dict(T=Quantity(500, "K"), p=Quantity(300, "kPa"))
    found = Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), efficiency=0.95, V_in=Quantity(30, "m/s"),
                                             m_dot=Quantity(2, "kg/s"))
    steps = found.steps()
    shown = steps.markdown()
    assert SI(steps.values["Vel_e"], "m/s") == pytest.approx(SI(found.V_out, "m/s"), rel=1e-9)
    assert SI(steps.values["A_e"], "m^2") == pytest.approx(SI(found.A_out, "m^2"), rel=1e-9)
    assert SI(steps.values["T_e"], "K") == pytest.approx(SI(found.T_out, "K"), rel=1e-9) and "kinetic energy" in shown
    rated = Nozzle(AIR).inlet(**start).solve(p_out=Quantity(200, "kPa"), V_out=found.V_out, V_in=Quantity(30, "m/s"))
    steps = rated.steps()
    steps.markdown()
    assert float(steps.values["eta_N"]) == pytest.approx(0.95, rel=1e-6)

    start = dict(T=Quantity(250, "K"), p=Quantity(60, "kPa"))
    found = Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), V_out=Quantity(60, "m/s"), efficiency=0.9)
    steps = found.steps()
    shown = steps.markdown()
    assert SI(steps.values["p_e"], "Pa") == pytest.approx(SI(found.p_out, "Pa"), rel=1e-9)
    assert SI(steps.values["T_e"], "K") == pytest.approx(SI(found.T_out, "K"), rel=1e-9) and r"\eta_{D}" in shown
    rated = Diffuser(AIR).inlet(**start).solve(V_in=Quantity(220, "m/s"), V_out=Quantity(60, "m/s"), p_out=found.p_out)
    steps = rated.steps()
    steps.markdown()
    assert float(steps.values["eta_D"]) == pytest.approx(0.9, rel=1e-6)


def test_a_nozzles_velocity_and_area_carry_the_uncertainty_their_steps_show():
    found = Nozzle(AIR).inlet(T=Quantity(500, "K"), p=Quantity(300, "kPa")).solve(
        p_out=Quantity(200, "kPa"), efficiency=0.95, m_dot=Quantity(2, "kg/s"))
    steps = found.steps()
    steps.markdown()
    for name, value, units in (("Vel_e", found.V_out, "m/s"), ("A_e", found.A_out, "cm^2")):
        step = steps.values[name]
        assert SI(value, units) == pytest.approx(SI(step, units), rel=1e-9)
        assert SI(step.uncertainty, units) > 0.004*SI(step, units)      # the enthalpy drop is known to about 1 %
        assert SI(value.uncertainty, units) == pytest.approx(SI(step.uncertainty, units), rel=1e-6)
    assert SI(found.V_out_s.uncertainty, "m/s") > SI(found.V_out.uncertainty, "m/s") > 1


# ---------------------------------------------------------------------- fan

def test_a_fan_by_its_energy_balance():
    found = Fan(rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1.006, "kJ/kg/K")).solve(
        pressure_rise=Quantity(500, "Pa"), efficiency=0.6, V_dot=Quantity(2, "m^3/s"))
    assert SI(found.air_power, "W") == pytest.approx(1000.0) and SI(found.power_in, "W") == pytest.approx(1000/0.6)
    assert SI(found.m_dot, "kg/s") == pytest.approx(2.4) and SI(found.w_in, "J/kg") == pytest.approx(1000/0.6/2.4)
    # all of the power warms the air
    assert SI(found.temperature_rise, "delta_degC") == pytest.approx(SI(found.power_in, "W")/(2.4*1006), rel=1e-12)
    by_mass = Fan(rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1006.0, "J/kg/K")).solve(pressure_rise=Quantity(500.0, "Pa"), efficiency=0.6, m_dot=Quantity(2.4, "kg/s"))
    assert SI(by_mass.power_in, "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-12)
    assert SI(by_mass.V_dot, "m^3/s") == pytest.approx(2.0)
    assert [formula.id for formula in found.formulas] == ["pumping_power", "fan_temperature_rise"]
    plain = Fan(rho=Quantity(1.2, "kg/m^3")).solve(pressure_rise=Quantity(500.0, "Pa"), efficiency=0.6, V_dot=Quantity(2.0, "m^3/s"))
    assert [formula.id for formula in plain.formulas] == ["pumping_power"]
    with pytest.raises(AttributeError, match="needs the specific heat"):
        plain.temperature_rise
    with pytest.raises(TypeError, match="one of them"):
        Fan(rho=Quantity(1.2, "kg/m^3")).solve(pressure_rise=Quantity(500.0, "Pa"), efficiency=0.6)
    with pytest.raises(ValueError, match="above 0 and at most 1"):
        Fan(rho=Quantity(1.2, "kg/m^3")).solve(pressure_rise=Quantity(500.0, "Pa"), efficiency=0.0, V_dot=Quantity(2.0, "m^3/s"))
    with pytest.raises(ValueError, match="must be positive"):
        Fan(rho=Quantity(1.2, "kg/m^3")).solve(pressure_rise=Quantity(-5.0, "Pa"), efficiency=0.6, V_dot=Quantity(2.0, "m^3/s"))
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
    # the table writes a unit mass one way: kg, as the states table does, on every line
    assert "kJ/K/kg" in found.table().splitlines()[-1] and "kg_" not in found.table()
    with pytest.raises(ValueError, match="lowers the pressure"):
        Valve(AIR).inlet(T=Quantity(300.0, "K"), p=Quantity(5e5, "Pa")).solve(p_out=Quantity(6e5, "Pa"))
    with pytest.raises(ValueError, match="lowers the pressure"):
        Valve(AIR).inlet(T=Quantity(300.0, "K"), p=Quantity(5e5, "Pa")).solve(pressure_drop=Quantity(6e5, "Pa"))
    with pytest.raises(TypeError, match="one of them"):
        Valve(AIR).inlet(T=Quantity(300.0, "K"), p=Quantity(5e5, "Pa")).solve()


# ------------------------------------------------------- with the other tools

def test_a_compressors_outlet_is_a_condensers_inlet():
    """A refrigerator's high side: the compressor's outlet goes into a
    condenser as its hot stream, and the valve takes saturated liquid at
    the same pressure down to the evaporator's"""
    found = compressor(m_dot=Quantity(0.05, "kg/s"))
    condenser = kj.exchangers.HeatExchanger("counterflow")
    condenser.hot(fluid=R134A, m_dot=Quantity(0.05, "kg/s"), p=found.p_out, h_in=found.h_out, x_out=0)
    condenser.cold(fluid=WATER, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    condenser.solve()
    assert SI(condenser.hot.T_in, "K") == pytest.approx(SI(found.T_out, "K"), abs=1e-6)
    valve = Valve(R134A).inlet(p=found.p_out, h=condenser.hot.h_out).solve(p_out=found.p_in)
    # around the cycle: what the evaporator takes in is the condenser's heat less the compressor's work
    evaporator = 0.05*SI(found.h_in - valve.h_out, "J/kg")
    assert evaporator == pytest.approx(SI(condenser.q, "W") - SI(found.power_in, "W"), rel=1e-6)
    assert 2 < evaporator/SI(found.power_in, "W") < 5


def test_a_passages_pressure_drop_is_a_pumps_pressure_rise():
    passage = kj.exchangers.Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=20, tube_passes=2)
    passage.solve(m_dot=Quantity(4, "kg/s"), rho=Quantity(990, "kg/m^3"), mu=Quantity(6e-4, "Pa*s"))
    found = Pump(rho=Quantity(990, "kg/m^3")).solve(pressure_rise=passage.pressure_drop, efficiency=0.7, m_dot=Quantity(4, "kg/s"))
    assert SI(found.power_in, "W") == pytest.approx(SI(passage.pumping_power, "W")/0.7, rel=1e-9)


# ------------------------------------------------------------------- showing

def test_the_steps_reach_each_devices_answer():
    found = compressor(m_dot=Quantity(0.05, "kg/s"))
    steps = found.steps()
    shown = steps.markdown()
    assert SI(steps.values["h_e"], "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
    assert SI(steps.values["T_e"], "K") == pytest.approx(SI(found.T_out, "K"), rel=1e-12)
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-12)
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

    for options in (dict(m_dot=Quantity(20, "kg/s")), dict(m_dot=Quantity(20, "kg/s"), incompressible=True),
                    dict(V_dot=Quantity(20, "L/s")), dict(V_dot=Quantity(20, "L/s"), incompressible=True)):
        found = pump(**options)
        steps = found.steps()
        shown = steps.markdown()
        assert SI(steps.values["h_e"], "J/kg") == pytest.approx(SI(found.h_out, "J/kg"), rel=1e-12)
        assert SI(steps.values["H"], "m") == pytest.approx(SI(found.head, "m"), rel=1e-12)
        assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-9) and r"\eta_{p}" in shown
        assert ("h_e_s" in steps.values) is not found.incompressible
    found = Pump(rho=Quantity(998, "kg/m^3")).solve(pressure_rise=Quantity(150, "kPa"), efficiency=0.7, V_dot=Quantity(12, "L/s"))
    steps = found.steps()
    steps.markdown()
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-9)
    by_rise = Pump(WATER).inlet(p=Quantity(10, "kPa"), x=0).solve(pressure_rise=Quantity(7.99, "MPa"), efficiency=0.85)
    steps = by_rise.steps()
    steps.markdown()
    assert SI(steps.values["p_e"], "Pa") == pytest.approx(8e6) and "Wdot_in" not in steps.values

    found = Fan(rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1.006, "kJ/kg/K")).solve(
        pressure_rise=Quantity(500, "Pa"), efficiency=0.6, m_dot=Quantity(2.4, "kg/s"))
    steps = found.steps()
    steps.markdown()
    assert SI(steps.values["Wdot_in"], "W") == pytest.approx(SI(found.power_in, "W"), rel=1e-12)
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
    assert kj.devices.Compressor is Compressor and kj.devices.Valve is Valve and kj.devices.Turbine is Turbine
    for name, figure, device in (("throttling_valve", "throttling_valve", "valve"), ("fan_temperature_rise", "fan_in_duct", "fan"),
                                 ("diffuser_isentropic_efficiency", "adiabatic_diffuser", "diffuser")):
        formula = getattr(F, name)
        assert formula.id == name and formula.figures[0].file == f"figures/{figure}.svg" and device in str(formula.applies_to)
    assert SI(F.fan_temperature_rise(Delta_p=Quantity(1, "kPa"), rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1006, "J/kg/K"), eta=0.8),
              "K") == pytest.approx(1.0, rel=0.05)
