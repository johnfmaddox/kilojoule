"""
What kj.exchangers and kj.devices have in common: an input with units is
given as a quantity, a stream is given and read back the same way in every
tool, a mistake leaves a solved tool as it was, and a line of a cell that
only says what a stream is shows the tool, not an error.
"""

import logging

import pytest

import kilojoule as kj
from kilojoule import Quantity, exchangers
from kilojoule.devices import Compressor, Diffuser, Fan, Nozzle, Pump, Turbine, Valve
from kilojoule.display._steps import _Lines
from kilojoule.exchangers import (AirStream, CoolingCoil, CoolingTower, Coolant, EnthalpyWheel, EvaporativeCooler,
                                  HeatExchanger, Passage, SprayWater, Stream, TowerWater, TubeFluid)

WATER, R134A = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
Q = Quantity


def exchanger():
    return HeatExchanger("shell and tube").hot(C=Q(4.2, "kW/K"), T_in=Q(150, "degC")).cold(
        m_dot=Q(1.5, "kg/s"), c_p=Q(4.18, "kJ/kg/K"), T_in=Q(20, "degC"))


def tower():
    return CoolingTower().water(m_dot=Q(10, "kg/s"), T_in=Q(40, "degC")).air(
        m_dot=Q(9, "kg/s"), T_in=Q(30, "degC"), wet_bulb_temperature=Q(24, "degC"))


def coil():
    return CoolingCoil().air(m_dot=Q(2, "kg/s"), T_in=Q(27, "degC"), relative_humidity=0.5).coolant(
        m_dot=Q(1.5, "kg/s"), c_p=Q(4.19, "kJ/kg/K"), T_in=Q(6, "degC"))


def cooler():
    return EvaporativeCooler().fluid(T=Q(35, "degC")).air(
        m_dot=Q(6, "kg/s"), T_in=Q(30, "degC"), wet_bulb_temperature=Q(24, "degC")).water(m_dot=Q(4.5, "kg/s"))


def wheel():
    return EnthalpyWheel().supply(m_dot=Q(1.2, "kg/s"), T_in=Q(35, "degC"), relative_humidity=0.5).exhaust(
        m_dot=Q(1, "kg/s"), T_in=Q(24, "degC"), relative_humidity=0.5)


def compressor():
    return Compressor(R134A).inlet(p=Q(200, "kPa"), x=1)


# ------------------------------------------------------------------- units

@pytest.mark.parametrize("call, what", [
    (lambda: HeatExchanger().hot(C=4200, T_in=Q(400, "K")), "W/K"),
    (lambda: HeatExchanger().hot(C=Q(4200, "W/K"), T_in=150), "K"),
    (lambda: HeatExchanger().hot(C=Q(4200, "W/K"), T_in=Q(400, "K"), T_out=80), "K"),
    (lambda: HeatExchanger().hot(m_dot=2, c_p=Q(4180, "J/kg/K"), T_in=Q(400, "K")), "kg/s"),
    (lambda: HeatExchanger().hot(m_dot=Q(2, "kg/s"), c_p=4180, T_in=Q(400, "K")), "J/kg/K"),
    (lambda: HeatExchanger().hot(T=120), "K"),
    (lambda: HeatExchanger().hot(fluid=WATER, m_dot=Q(2, "kg/s"), p=2e5, T_in=Q(360, "K")), "Pa"),
    (lambda: HeatExchanger().hot(fluid=WATER, m_dot=Q(2, "kg/s"), p=Q(2, "bar"), h_in=3e5), "J/kg"),
    (lambda: HeatExchanger().hot(fluid=WATER, m_dot=Q(2, "kg/s"), p=Q(2, "bar"), T_in=Q(360, "K"), h_out=2e5), "J/kg"),
    (lambda: exchanger().solve(UA=9000), "W/K"),
    (lambda: exchanger().solve(q=3e5), "W"),
    (lambda: exchanger().solve(A=8, U=Q(1200, "W/m^2/K")), "m^2"),
    (lambda: exchanger().solve(A=Q(8, "m^2"), U=1200), "W/m^2/K"),
    (lambda: exchanger().solve(A=Q(8, "m^2"), U=Q(1200, "W/m^2/K"), fouling=4e-4), "m^2*K/W"),
    (lambda: exchanger().solve(UA=Q(9, "kW/K"), fouling=2e-5), "K/W"),
    (lambda: HeatExchanger().hot(C=Q(4200, "W/K"), T_in=Q(400, "K")).cold(
        C=Q(6000, "W/K"), T_in=Q(300, "K")).solve(pinch=5), "delta_degC"),
    (lambda: exchanger().solve(UA=Q(9, "kW/K")).off_design("cold", m_dot=[1.0, 2.0]), "kg/s"),
    (lambda: exchanger().solve(UA=Q(9, "kW/K")).off_design("hot", T_in=120), "K"),
    (lambda: CoolingTower().water(m_dot=10, T_in=Q(40, "degC")), "kg/s"),
    (lambda: CoolingTower().water(m_dot=Q(10, "kg/s"), T_in=40), "K"),
    (lambda: CoolingTower().air(m_dot=Q(9, "kg/s"), T_in=Q(30, "degC"), wet_bulb_temperature=24), "K"),
    (lambda: tower().solve(T_out=28), "K"),
    (lambda: tower().solve(approach=4), "delta_degC"),
    (lambda: coil().solve(hA_air=8000, hA_coolant=Q(12, "kW/K")), "W/K"),
    (lambda: coil().solve(hA_air=Q(8, "kW/K"), hA_coolant=12000), "W/K"),
    (lambda: CoolingCoil().coolant(C=6285, T_in=Q(6, "degC")), "W/K"),
    (lambda: EvaporativeCooler().water(m_dot=4.5), "kg/s"),
    (lambda: EvaporativeCooler().fluid(T=35), "K"),
    (lambda: cooler().solve(UA=30000, KA=Q(5.4, "kg/s")), "W/K"),
    (lambda: cooler().solve(UA=Q(30, "kW/K"), KA=5.4), "kg/s"),
    (lambda: EnthalpyWheel().supply(m_dot=1.2, T_in=Q(35, "degC"), relative_humidity=0.5), "kg/s"),
    (lambda: Passage(D=0.016, L=Q(3, "m")), "m"),
    (lambda: Passage(D=Q(16, "mm"), L=3), "m"),
    (lambda: Passage(D=Q(16, "mm"), L=Q(3, "m"), roughness=1e-6), "m"),
    (lambda: Passage(D=Q(16, "mm"), L=Q(3, "m"), flow_area=2e-4), "m^2"),
    (lambda: Passage(D=Q(16, "mm"), L=Q(3, "m")).solve(m_dot=0.1, rho=Q(998, "kg/m^3"), mu=Q(1, "mPa*s")), "kg/s"),
    (lambda: Passage(D=Q(16, "mm"), L=Q(3, "m")).solve(m_dot=Q(0.1, "kg/s"), rho=998, mu=Q(1, "mPa*s")), "kg/m^3"),
    (lambda: Passage(D=Q(16, "mm"), L=Q(3, "m")).solve(m_dot=Q(0.1, "kg/s"), rho=Q(998, "kg/m^3"), mu=1e-3), "Pa*s"),
    (lambda: Compressor(R134A).inlet(p=200, x=1), "Pa"),
    (lambda: compressor().solve(p_out=1000, efficiency=0.8), "Pa"),
    (lambda: compressor().solve(p_out=Q(1, "MPa"), T_out=350), "K"),
    (lambda: compressor().solve(p_out=Q(1, "MPa"), efficiency=0.8, m_dot=0.05), "kg/s"),
    (lambda: Pump(rho=998), "kg/m^3"),
    (lambda: Pump(rho=Q(998, "kg/m^3")).solve(pressure_rise=1.5e5, efficiency=0.7), "Pa"),
    (lambda: Fan(rho=Q(1.2, "kg/m^3")).solve(pressure_rise=Q(500, "Pa"), efficiency=0.6, V_dot=2), "m^3/s"),
    (lambda: Turbine(WATER).inlet(T=450, p=Q(8, "MPa")), "K"),
    (lambda: Valve(R134A).inlet(p=Q(1, "MPa"), x=0).solve(pressure_drop=8e5), "Pa"),
    (lambda: Nozzle(WATER).inlet(T=Q(300, "degC"), p=Q(1, "MPa")).solve(p_out=Q(500, "kPa"), efficiency=0.95, V_in=10), "m/s"),
    (lambda: Diffuser(WATER).inlet(T=Q(300, "degC"), p=Q(1, "MPa")).solve(V_in=300, efficiency=0.9), "m/s"),
])
def test_an_input_with_units_is_given_as_a_quantity(call, what):
    """The message names the units it is given in, as the formulas' does"""
    with pytest.raises(TypeError, match="as (a quantity|quantities)") as raised:
        call()
    assert f"in {what}, or anything that converts" in str(raised.value)


def test_a_number_without_units_stays_a_number():
    assert exchanger().solve(effectiveness=0.5).effectiveness == pytest.approx(0.5)
    assert tower().solve(NTU=1.5).NTU == pytest.approx(1.5, rel=1e-6)
    assert Passage(D=Q(16, "mm"), L=Q(3, "m"), K_pass=1.5).K_pass == 1.5
    assert compressor().solve(pressure_ratio=5, efficiency=0.8).pressure_ratio == pytest.approx(5)


# ----------------------------------------------------------------- streams

@pytest.mark.parametrize("make, solve, streams", [
    (exchanger, dict(UA=Q(9, "kW/K")), dict(hot=Stream, cold=Stream)),
    (tower, dict(NTU=1.5), dict(water=TowerWater, air=AirStream)),
    (coil, dict(hA_air=Q(8, "kW/K"), hA_coolant=Q(12, "kW/K")), dict(air=AirStream, coolant=Coolant)),
    (cooler, dict(UA=Q(30, "kW/K"), KA=Q(5.4, "kg/s")), dict(fluid=TubeFluid, air=AirStream, water=SprayWater)),
    (wheel, dict(sensible=0.75, latent=0.7), dict(supply=AirStream, exhaust=AirStream)),
], ids=["exchanger", "tower", "coil", "cooler", "wheel"])
def test_every_stream_is_given_by_calling_it_and_holds_its_states(make, solve, streams):
    tool = make()
    for name, kind in streams.items():
        stream = getattr(tool, name)
        assert isinstance(stream, kind)
        leaves_at = "T_max" if kind is SprayWater else "T_out"     # the spray water goes round and round
        with pytest.raises(RuntimeError, match="solve the .* first"):
            getattr(stream, leaves_at)
        # one that hasn't been given says how to
        with pytest.raises(RuntimeError, match=rf"first: {name}\("):
            getattr(type(tool)(), name).m_dot
    assert tool.solve(**solve) is tool
    for name in streams:
        stream = getattr(tool, name)
        assert stream.T_in.check("[temperature]")
        assert getattr(stream, "T_max" if isinstance(stream, SprayWater) else "T_out").check("[temperature]")
        assert name in repr(stream) or type(stream).__name__ in repr(stream)


def test_a_stream_is_the_same_object_and_calling_it_gives_the_tool_back():
    hx = HeatExchanger("counterflow")
    hot = hx.hot
    assert hx.hot(C=Q(1, "kW/K"), T_in=Q(400, "K")) is hx and hx.hot is hot
    assert hot.C.to("W/K").magnitude == pytest.approx(1000) and hot.T_in.to("K").magnitude == pytest.approx(400)
    # given again, it replaces what was given before, and the exchanger is to be solved again
    hx.cold(C=Q(2, "kW/K"), T_in=Q(300, "K")).solve(UA=Q(1, "kW/K"))
    before = hx.q.magnitude
    hx.hot(C=Q(1, "kW/K"), T_in=Q(420, "K"))
    with pytest.raises(RuntimeError, match="solve the exchanger first"):
        hx.q
    assert hx.solve(UA=Q(1, "kW/K")).q.magnitude == pytest.approx(1.2*before)


@pytest.mark.parametrize("make, solve, wrong", [
    (exchanger, dict(UA=Q(9, "kW/K")), lambda tool: tool.hot(C=Q(1, "kW/K"))),
    (exchanger, dict(UA=Q(9, "kW/K")), lambda tool: tool.hot(C=5000, T_in=Q(400, "K"))),
    (tower, dict(NTU=1.5), lambda tool: tool.air(m_dot=Q(1, "kg/s"), T_in=Q(30, "degC"))),
    (coil, dict(hA_air=Q(8, "kW/K"), hA_coolant=Q(12, "kW/K")), lambda tool: tool.coolant(T_in=Q(5, "degC"))),
    (cooler, dict(UA=Q(30, "kW/K"), KA=Q(5.4, "kg/s")), lambda tool: tool.water(m_dot=Q(-1, "kg/s"))),
    (wheel, dict(sensible=0.75), lambda tool: tool.supply(m_dot=Q(1, "kg/s"), T_in=Q(30, "degC"))),
])
def test_a_mistake_in_a_stream_leaves_the_solved_tool_as_it_was(make, solve, wrong):
    tool = make().solve(**solve)
    before = tool.q.magnitude, repr(tool), tool.table()
    with pytest.raises((TypeError, ValueError)):
        wrong(tool)
    assert (tool.q.magnitude, repr(tool), tool.table()) == before


def test_a_stream_that_condenses_or_boils_is_given_as_its_temperature():
    hx = HeatExchanger("cross flow").hot(T=Q(120, "degC")).cold(C=Q(4.2, "kW/K"), T_in=Q(20, "degC"))
    hx.solve(UA=Q(6, "kW/K"))
    assert hx.hot.T_in.to("degC").magnitude == pytest.approx(120) == pytest.approx(hx.hot.T_out.to("degC").magnitude)
    with pytest.raises(AttributeError, match="one temperature"):
        hx.hot.C
    with pytest.raises(ValueError, match="given as that temperature"):
        hx.hot(C=Q(float("inf"), "W/K"), T_in=Q(120, "degC"))
    with pytest.raises(TypeError, match="T is all there is to give"):
        hx.hot(T=Q(120, "degC"), T_in=Q(120, "degC"))
    with pytest.raises(TypeError, match="says nothing of the heat rate"):
        hx.hot(T=Q(120, "degC"), T_out=Q(110, "degC"))
    # off its design point the temperature is what changes
    curves = hx.off_design("hot", T=Q([110, 120, 130], "degC"))
    assert curves["q"].magnitude[1] == pytest.approx(hx.q.magnitude) and curves.name == "T"
    with pytest.raises(TypeError, match="change T, not T_in"):
        hx.off_design("hot", T_in=Q([110, 120], "degC"))
    # an evaporative cooler's fluid the same way
    assert repr(cooler()) == "EvaporativeCooler(condenser)"


def test_the_air_is_given_the_same_way_in_every_tool():
    """By its relative humidity, its wet-bulb temperature or its humidity ratio: one state of the air, one answer"""
    lookup = kj.humidair.Properties()
    T_in, humid = Q(27, "degC"), dict(relative_humidity=0.5)
    omega = float(lookup.humidity_ratio(temperature=T_in, **humid).magnitude)
    T_wb = lookup.wet_bulb_temperature(temperature=T_in, **humid)
    answers = []
    for state in (humid, dict(humidity_ratio=omega), dict(wet_bulb_temperature=T_wb)):
        tool = coil().air(m_dot=Q(2, "kg/s"), T_in=T_in, **state).solve(hA_air=Q(8, "kW/K"), hA_coolant=Q(12, "kW/K"))
        answers.append(tool.q.magnitude)
        assert tool.air.humidity_ratio_in.magnitude == pytest.approx(omega, rel=1e-4)
    assert answers == pytest.approx([answers[0]]*3, rel=1e-4)


# --------------------------------------------------------------- the names

def test_power_says_which_way_it_goes():
    flow = dict(m_dot=Q(2, "kg/s"))
    expanded = Turbine(WATER).inlet(T=Q(450, "degC"), p=Q(8, "MPa")).solve(p_out=Q(10, "kPa"), efficiency=0.85, **flow)
    for found, name, other in ((compressor().solve(p_out=Q(1, "MPa"), efficiency=0.8, **flow), "power_in", "power_out"),
                               (Pump(rho=Q(998, "kg/m^3")).solve(pressure_rise=Q(1, "bar"), efficiency=0.7, **flow), "power_in", "power_out"),
                               (Fan(rho=Q(1.2, "kg/m^3")).solve(pressure_rise=Q(500, "Pa"), efficiency=0.6, **flow), "power_in", "power_out"),
                               (expanded, "power_out", "power_in")):
        assert getattr(found, name).to("W").magnitude > 0 and f"{name} = " in found.table()
        assert not hasattr(found, other) and not hasattr(found, "power")


def test_a_compressor_that_ends_in_the_two_phase_region_gives_its_quality():
    wet = Compressor(R134A).inlet(p=Q(200, "kPa"), x=0.85).solve(p_out=Q(400, "kPa"), efficiency=0.8)
    expected = float(R134A.x(p=Q(400, "kPa"), h=wet.h_out).magnitude)
    assert 0 < wet.x_out < 1 and wet.x_out == pytest.approx(expected)
    assert "quality at the outlet" in wet.table()
    steps = wet.steps()
    steps.markdown()
    assert float(steps.values["x_e"]) == pytest.approx(wet.x_out)
    dry = compressor().solve(p_out=Q(1, "MPa"), efficiency=0.8)
    assert dry.x_out is None and "quality" not in dry.table() and "x_e" not in dry.steps().source


def test_what_the_formula_library_has_isnt_here_too():
    for name in ("regenerator_effectiveness", "axial_conduction_effectiveness", "temperature_effectiveness"):
        assert not hasattr(exchangers, name)
    assert not hasattr(HeatExchanger, "stream") and not hasattr(EvaporativeCooler, "condensing")
    assert exchangers.arrangement_effectiveness("counterflow", 2.0, 0.5) == pytest.approx(
        float(kj.formulas.counterflow_effectiveness(NTU=2.0, C_r=0.5)))


def test_a_pressure_drop_without_the_losses_of_a_pass_says_so():
    flow = dict(m_dot=Q(6, "kg/s"), rho=Q(992.3, "kg/m^3"), mu=Q(6.53e-4, "Pa*s"))
    build = lambda **more: Passage(D=Q(16, "mm"), L=Q(3, "m"), tubes=40, tube_passes=2, **more).solve(**flow)    # noqa: E731
    bare, fitted, none = build(), build(K_pass=1.5), build(K_pass=0)
    assert bare.K_pass is None and "friction only" in bare.table() and "K_pass" in bare.steps().markdown()
    assert "friction only" not in fitted.table() and "friction only" not in none.table()
    assert "K_pass" not in fitted.steps().markdown() and "K_pass" not in none.steps().markdown()
    assert bare.pressure_drop.magnitude == pytest.approx(none.pressure_drop.magnitude)
    assert bare.fittings_pressure_drop.magnitude == 0 and fitted.pressure_drop > bare.pressure_drop


# ----------------------------------------------------------------- in a cell

@pytest.mark.parametrize("name, tool, line", [
    ("hx", HeatExchanger("counterflow"), "hx.hot(C=Quantity(1, 'kW/K'), T_in=Quantity(400, 'K'))"),
    ("tower", CoolingTower(), "tower.water(m_dot=Quantity(10, 'kg/s'), T_in=Quantity(40, 'degC'))"),
    ("compressor", Compressor(R134A), "compressor.inlet(p=Quantity(200, 'kPa'), x=1)"),
    ("curves", HeatExchanger("counterflow"), "curves"),
])
def test_a_line_of_a_cell_that_only_gives_a_stream_shows_no_steps(name, tool, line, caplog):
    with caplog.at_level(logging.WARNING):
        shown = _Lines(None, namespace={name: tool, "Quantity": Quantity}, input_string=line, execute=True).cell_output
    assert not caplog.records and r"\frac" not in shown
    # asked for in so many words, there are none to show yet
    with pytest.raises(RuntimeError, match="first"):
        tool.steps()
