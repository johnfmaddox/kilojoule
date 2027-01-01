"""
Off-design curves: a solved exchanger, tower, coil, cooler or wheel solved
again at the same size as one input changes.

Each point is checked against the same tool built by hand with the changed
input and solved at the design point's size. The conductance that changes
with a flow rate is checked against the library's formula and against the
resistances in series it stands for. The steps reach the curves' answers.
"""

import logging
import math

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule import formulas as F
from kilojoule.display._steps import _Lines
from kilojoule.exchangers import CoolingCoil, CoolingTower, EnthalpyWheel, EvaporativeCooler, HeatExchanger, OffDesign

FLOWS = Quantity([0.5, 1.0, 1.5, 2.0, 3.0], "kg/s")


def exchanger(cold=1.5, hot_T=120.0, arrangement="shell and tube"):
    hx = HeatExchanger(arrangement)
    hx.hot(m_dot=Quantity(2, "kg/s"), c_p=Quantity(2.1, "kJ/kg/K"), T_in=Quantity(hot_T, "degC"))
    hx.cold(m_dot=Quantity(cold, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
    return hx


def sized(**more):
    return exchanger().solve(q=Quantity(150, "kW"), U=Quantity(600, "W/m^2/K"), **more)


def SI(value, units):
    """A quantity's number in `units`: a float, or an array for an array"""
    found = value.to(units).magnitude
    return float(found) if np.ndim(found) == 0 else np.asarray(found, dtype=float)


# ------------------------------------------------------------ heat exchanger

def test_an_exchanger_keeps_its_area_and_coefficient():
    design = sized()
    curves = design.off_design("cold", m_dot=FLOWS)
    assert isinstance(curves, OffDesign) and len(curves) == 5 and curves.design is design
    assert curves.stream == "cold" and curves.name == "m_dot"
    np.testing.assert_allclose(curves.values.to("kg/s").magnitude, [0.5, 1.0, 1.5, 2.0, 3.0])
    for flow, point in zip([0.5, 1.0, 1.5, 2.0, 3.0], curves.points):
        by_hand = exchanger(cold=flow).solve(A=design.A, U=Quantity(600, "W/m^2/K"))
        assert SI(point.q, "W") == pytest.approx(SI(by_hand.q, "W"), rel=1e-12)
        assert SI(point.A, "m^2") == pytest.approx(SI(design.A, "m^2"), rel=1e-12)
    # the design point is on the curve
    assert SI(curves["q"], "W")[2] == pytest.approx(150e3, rel=1e-9)
    assert SI(curves["hot.T_out"], "K")[2] == pytest.approx(SI(design.hot.T_out, "K"), rel=1e-12)
    # more of the cold stream cools the hot one further
    assert np.all(np.diff(SI(curves["q"], "W")) > 0) and np.all(np.diff(SI(curves["hot.T_out"], "K")) < 0)
    assert curves["effectiveness"].shape == (5,) and curves["effectiveness"].dimensionless
    # the design point itself is untouched
    assert SI(design.q, "W") == pytest.approx(150e3) and SI(design.cold._arguments["m_dot"], "kg/s") == 1.5


def test_an_exchanger_solved_without_a_coefficient_keeps_its_conductance():
    design = exchanger().solve(effectiveness=0.5)
    curves = design.off_design("hot", T_in=Quantity([100, 120, 140], "degC"))
    np.testing.assert_allclose(SI(curves["UA"], "W/K"), SI(design.UA, "W/K"), rtol=1e-12)
    # the heat capacity rates are the same, so the effectiveness is too
    np.testing.assert_allclose(curves["effectiveness"], 0.5, rtol=1e-9)
    np.testing.assert_allclose(SI(curves["q"], "W"), 0.5*4200.0*np.array([80.0, 100.0, 120.0]), rtol=1e-9)


@pytest.mark.parametrize("share, exponent", [(0.6, 0.8), (0.25, 0.6), (1.0, 0.8), (0.0, 0.8)])
def test_the_conductance_changes_as_the_librarys_formula_says(share, exponent):
    design = sized()
    curves = design.off_design("cold", m_dot=FLOWS, resistance_share=share, flow_exponent=exponent)
    UA_d = SI(design.UA, "W/K")
    for flow, point in zip(FLOWS, curves.points):
        expected = F.off_design_conductance(UA_d=design.UA, s=share, mdot=flow, mdot_d=Quantity(1.5, "kg/s"), n=exponent)
        assert SI(point.UA, "W/K") == pytest.approx(SI(expected, "W/K"), rel=1e-10)
        # the same from the two resistances in series
        ratio = SI(flow, "kg/s")/1.5
        own, rest = share/UA_d, (1 - share)/UA_d
        assert SI(point.UA, "W/K") == pytest.approx(1/(own/ratio**exponent + rest), rel=1e-10)
        # the area stays; the coefficient is what changes
        assert SI(point.A, "m^2") == pytest.approx(SI(design.A, "m^2"), rel=1e-12)
        by_hand = exchanger(cold=SI(flow, "kg/s")).solve(UA=point.UA)
        assert SI(point.q, "W") == pytest.approx(SI(by_hand.q, "W"), rel=1e-10)
    assert SI(curves["q"], "W")[2] == pytest.approx(150e3, rel=1e-9)
    if share == 0.0:
        np.testing.assert_allclose(SI(curves["UA"], "W/K"), UA_d, rtol=1e-12)
    if share == 1.0:
        np.testing.assert_allclose(SI(curves["UA"], "W/K"), UA_d*(FLOWS.magnitude/1.5)**exponent, rtol=1e-12)


def test_the_two_formulas_agree_with_each_other():
    factor = F.coefficient_flow_factor(mdot=Quantity(1, "kg/s"), mdot_d=Quantity(2, "kg/s"), n=0.8)
    assert float(factor) == pytest.approx(0.5**0.8)
    whole = F.off_design_conductance(UA_d=Quantity(10, "kW/K"), s=1.0, mdot=Quantity(1, "kg/s"), mdot_d=Quantity(2, "kg/s"), n=0.8)
    assert SI(whole, "W/K") == pytest.approx(1e4*0.5**0.8)
    assert SI(F.off_design_conductance(UA_d=Quantity(10, "kW/K"), s=0.6, mdot=Quantity(1, "kg/s"),
                                       mdot_d=Quantity(2, "kg/s")), "W/K") == pytest.approx(6922.0407, rel=1e-7)


def test_the_shortcut_stays_close_to_the_correlation_worked_at_each_flow_rate():
    """Water heated in 20 tubes by condensing steam: the tube side's
    coefficient from Gnielinski's correlation at each flow rate, against
    its share of the design resistance and an exponent of 0.8"""
    water = kj.realfluid.Properties("Water")
    T_m, p = Quantity(45, "degC"), Quantity(2, "bar")
    rho, mu, k, Pr, c_p = (getattr(water, name)(T=T_m, p=p) for name in ("rho", "mu", "k", "Pr", "c_p"))
    D, h_o, R_f = Quantity(16, "mm"), Quantity(9000, "W/m^2/K"), Quantity(0.0002, "m^2*K/W")

    def inside(flow):
        V = F.tube_pass_velocity(mdot=flow, rho=rho, N_t=20, A_c=math.pi*D**2/4)
        Re_D = (rho*V*D/mu).to("")
        f = F.moody_friction_factor(Re_D=Re_D, epsilon=Quantity(0, "mm"), D=D)
        return (F.gnielinski(Re_D=Re_D, Pr=Pr, f=f)*k/D).to("W/m^2/K")

    h_i = inside(Quantity(4, "kg/s"))
    heater = HeatExchanger("counterflow")
    heater.hot(T=Quantity(120, "degC"))
    heater.cold(m_dot=Quantity(4, "kg/s"), c_p=c_p, T_in=Quantity(20, "degC"), T_out=Quantity(70, "degC"))
    heater.solve(U=1/(1/h_i + 1/h_o), fouling=R_f)
    share = float(((1/h_i)/(1/heater.U)).to(""))
    assert 0.3 < share < 0.4
    flows = Quantity([2.0, 3.0, 4.0, 6.0, 8.0], "kg/s")
    worked = heater.off_design("cold", m_dot=flows, size=lambda flow: {"A": heater.A, "U": 1/(1/inside(flow) + 1/h_o),
                                                                        "fouling": R_f})
    short = heater.off_design("cold", m_dot=flows, resistance_share=share, flow_exponent=0.8)
    np.testing.assert_allclose(SI(short["q"], "W"), SI(worked["q"], "W"), rtol=0.02)
    assert SI(short["q"], "W")[2] == pytest.approx(SI(worked["q"], "W")[2], rel=1e-9)
    assert "U (W/m²/K)" in short.table("U")


def test_a_heat_capacity_rate_changes_as_a_flow_rate_does():
    design = sized()
    by_flow = design.off_design("cold", m_dot=FLOWS, resistance_share=0.6, flow_exponent=0.8)
    by_rate = design.off_design("cold", C=Quantity(FLOWS.magnitude*4180.0, "W/K"), resistance_share=0.6, flow_exponent=0.8)
    np.testing.assert_allclose(SI(by_rate["q"], "W"), SI(by_flow["q"], "W"), rtol=1e-10)
    np.testing.assert_allclose(SI(by_rate.values, "W/K"), FLOWS.magnitude*4180.0)
    # a stream given as a heat capacity rate has no flow rate to change
    given_C = HeatExchanger("counterflow")
    given_C.hot(C=Quantity(4200.0, "W/K"), T_in=Quantity(400.0, "K"))
    given_C.cold(C=Quantity(6000.0, "W/K"), T_in=Quantity(300.0, "K"))
    given_C.solve(UA=Quantity(3000.0, "W/K"))
    with pytest.raises(TypeError, match="change C"):
        given_C.off_design("cold", m_dot=Quantity([1.0, 2.0], "kg/s"))
    assert len(given_C.off_design("cold", C=Quantity([4000.0, 6000.0, 8000.0], "W/K"))) == 3


def test_deposits_stay_as_the_flow_changes():
    fouling = Quantity(2e-4, "m^2*K/W")
    design = sized(fouling=fouling)
    assert design.cleanliness < 1
    held = design.off_design("cold", m_dot=FLOWS)
    for point in held.points:
        assert SI(point.U_clean, "W/m^2/K") == pytest.approx(600.0) and point.cleanliness == pytest.approx(design.cleanliness)
        assert SI(point.A, "m^2") == pytest.approx(SI(design.A, "m^2"), rel=1e-12)
    curves = design.off_design("cold", m_dot=FLOWS, resistance_share=0.5, flow_exponent=0.8)
    U_d = SI(design.U, "W/m^2/K")
    for flow, point in zip(FLOWS.magnitude, curves.points):
        assert SI(point.U, "W/m^2/K") == pytest.approx(U_d/(0.5*(flow/1.5)**-0.8 + 0.5), rel=1e-10)
        # the deposits' resistance is the same at every flow rate
        assert 1/SI(point.U, "W/m^2/K") - 1/SI(point.U_clean, "W/m^2/K") == pytest.approx(2e-4, rel=1e-9)
    # the stream's share can't be more than what the deposits leave
    with pytest.raises(ValueError, match="deposits"):
        design.off_design("cold", m_dot=FLOWS, resistance_share=0.95, flow_exponent=0.8)
    # a conductance with the whole of the fouling resistance
    lumped = exchanger().solve(UA=Quantity(3, "kW/K"), fouling=Quantity(5e-5, "K/W"))
    again = lumped.off_design("cold", m_dot=FLOWS, resistance_share=0.4, flow_exponent=0.8)
    for flow, point in zip(FLOWS.magnitude, again.points):
        assert SI(point.UA, "W/K") == pytest.approx(SI(lumped.UA, "W/K")/(0.4*(flow/1.5)**-0.8 + 0.6), rel=1e-10)
        assert 1/SI(point.UA, "W/K") - 1/SI(point.UA_clean, "W/K") == pytest.approx(5e-5, rel=1e-9)
    same = lumped.off_design("cold", m_dot=FLOWS)
    np.testing.assert_allclose(SI(same["UA"], "W/K"), SI(lumped.UA, "W/K"), rtol=1e-12)
    np.testing.assert_allclose(SI(same["UA_clean"], "W/K"), 3000.0, rtol=1e-12)


def condenser(U=None):
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
    hx = HeatExchanger("counterflow")
    hx.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
    hx.cold(fluid=water, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    return hx.solve(pinch=Quantity(3, "delta_degC")) if U is None else hx.solve(pinch=Quantity(3, "delta_degC"), U=U)


def test_an_exchanger_whose_streams_change_phase():
    design = condenser()
    curves = design.off_design("cold", m_dot=Quantity([0.2, 0.4, 0.8], "kg/s"))
    np.testing.assert_allclose(SI(curves["UA"], "W/K"), SI(design.UA, "W/K"), rtol=1e-6)
    assert SI(curves["q"], "W")[1] == pytest.approx(SI(design.q, "W"), rel=1e-6)
    assert np.all(np.diff(SI(curves["q"], "W")) > 0)
    # an inlet given another way takes the place of the one it had
    wet = design.off_design("hot", x_in=[0.6, 0.8, 1.0])
    assert np.all(np.diff(SI(wet["q"], "W")) > 0) and wet.values.tolist() == [0.6, 0.8, 1.0]
    with pytest.raises(TypeError, match="looked up"):
        design.off_design("cold", C=Quantity([1000.0], "W/K"))
    # a coefficient for each phase stays, with the area
    by_phase = lambda hot, cold: Quantity(900 if hot == "two-phase" else 300, "W/m^2/K")    # noqa: E731
    zoned = condenser(U=by_phase)
    kept = zoned.off_design("cold", m_dot=Quantity([0.3, 0.4], "kg/s"))
    np.testing.assert_allclose(SI(kept["A"], "m^2"), SI(zoned.A, "m^2"), rtol=1e-9)
    assert SI(kept["q"], "W")[1] == pytest.approx(SI(zoned.q, "W"), rel=1e-5)
    with pytest.raises(TypeError, match="each phase"):
        zoned.off_design("cold", m_dot=Quantity([0.3, 0.4], "kg/s"), resistance_share=0.5, flow_exponent=0.8)


def test_a_function_gives_the_size_at_each_value():
    design = sized()
    U = lambda flow: Quantity(600*SI(flow, "kg/s")/1.5, "W/m^2/K")    # noqa: E731
    curves = design.off_design("cold", m_dot=FLOWS, size=lambda flow: {"A": design.A, "U": U(flow)})
    np.testing.assert_allclose(SI(curves["U"], "W/m^2/K"), 600*FLOWS.magnitude/1.5, rtol=1e-12)
    assert SI(curves["q"], "W")[2] == pytest.approx(150e3, rel=1e-9) and curves.flow_exponent is None
    with pytest.raises(TypeError, match="in place of"):
        design.off_design("cold", m_dot=FLOWS, size=lambda flow: {"UA": Quantity(1.0, "W/K")}, resistance_share=0.5, flow_exponent=0.8)
    with pytest.raises(TypeError, match="as a dict"):
        design.off_design("cold", m_dot=FLOWS, size=lambda flow: 3.0)
    with pytest.raises(TypeError, match="function"):
        design.off_design("cold", m_dot=FLOWS, size=3.0)


def test_what_makes_no_sense():
    design = sized()
    with pytest.raises(RuntimeError, match="solve the exchanger first"):
        exchanger().off_design("cold", m_dot=FLOWS)
    with pytest.raises(ValueError, match="'hot' and 'cold'; not 'warm'"):
        design.off_design("warm", m_dot=FLOWS)
    with pytest.raises(TypeError, match="the one input that changes"):
        design.off_design("cold")
    with pytest.raises(TypeError, match="the one input that changes"):
        design.off_design("cold", m_dot=FLOWS, T_in=Quantity([300.0], "K"))
    with pytest.raises(TypeError, match="not T_out"):
        design.off_design("cold", T_out=Quantity([300.0], "K"))
    with pytest.raises(TypeError, match="together"):
        design.off_design("cold", m_dot=FLOWS, resistance_share=0.5)
    with pytest.raises(TypeError, match="together"):
        design.off_design("cold", m_dot=FLOWS, flow_exponent=0.8)
    with pytest.raises(TypeError, match="m_dot or C"):
        design.off_design("cold", T_in=Quantity([300.0], "K"), resistance_share=0.5, flow_exponent=0.8)
    with pytest.raises(ValueError, match="between 0 and 1"):
        design.off_design("cold", m_dot=FLOWS, resistance_share=1.5, flow_exponent=0.8)
    with pytest.raises(ValueError, match="one value at least"):
        design.off_design("cold", m_dot=[])
    # the value that can't be solved is named
    with pytest.raises(ValueError, match=r"at T_in = 10 °C: the hot stream enters"):
        design.off_design("hot", T_in=Quantity([10, 120], "degC"))
    with pytest.raises(AttributeError, match="has no result 'T_out'"):
        design.off_design("cold", m_dot=FLOWS)["T_out"]
    with pytest.raises(AttributeError, match="not a number"):
        design.off_design("cold", m_dot=FLOWS)["table"]
    # one value
    one = design.off_design("cold", m_dot=Quantity(1.0, "kg/s"))
    assert len(one) == 1 and SI(one.values, "kg/s")[0] == 1.0 and "1 value)" in repr(one)


# --------------------------------------------------------------------- tower

def tower(wet_bulb=22.0, water=10.0):
    found = CoolingTower()
    found.water(Quantity(water, "kg/s"), Quantity(40, "degC"))
    found.air(Quantity(9, "kg/s"), Quantity(30, "degC"), wet_bulb_temperature=Quantity(wet_bulb, "degC"))
    return found


def test_a_tower_against_the_wet_bulb_temperature():
    design = tower().solve(T_out=Quantity(28, "degC"))
    wet_bulbs = [14.0, 18.0, 22.0, 26.0]
    curves = design.off_design("air", wet_bulb_temperature=Quantity(wet_bulbs, "degC"))
    for wet_bulb, point in zip(wet_bulbs, curves.points):
        by_hand = tower(wet_bulb).solve(NTU=design.NTU)
        assert SI(point.water.T_out, "K") == pytest.approx(SI(by_hand.water.T_out, "K"), abs=1e-9)
    assert SI(curves["water.T_out"], "degC")[2] == pytest.approx(28.0, abs=1e-6)
    # colder water from drier air, and a wider approach
    assert np.all(np.diff(SI(curves["water.T_out"], "K")) > 0) and np.all(np.diff(SI(curves["approach"], "delta_degC")) < 0)
    np.testing.assert_allclose(curves["NTU"], design.NTU, rtol=1e-9)
    # the air's state given another way takes the place of its wet bulb
    humid = design.off_design("air", relative_humidity=[0.3, 0.6, 0.9])
    assert np.all(np.diff(SI(humid["water.T_out"], "K")) > 0)


def test_a_tower_keeps_its_conductance_as_the_water_flow_changes():
    design = tower().solve(T_out=Quantity(28, "degC"))
    flows = np.array([6.0, 8.0, 10.0, 12.0])
    held = design.off_design("water", m_dot=Quantity(flows, "kg/s"))
    np.testing.assert_allclose(held["NTU"]*flows, design.NTU*10.0, rtol=1e-8)
    scaled = design.off_design("water", m_dot=Quantity(flows, "kg/s"), flow_exponent=0.4)
    np.testing.assert_allclose(scaled["NTU"], design.NTU*(flows/10.0)**(0.4 - 1), rtol=1e-8)
    for flow, point in zip(flows, scaled.points):
        by_hand = tower(water=flow).solve(NTU=design.NTU*(flow/10.0)**-0.6)
        assert SI(point.water.T_out, "K") == pytest.approx(SI(by_hand.water.T_out, "K"), abs=1e-8)
    air = design.off_design("air", m_dot=Quantity([6, 9, 12], "kg/s"), flow_exponent=0.6)
    np.testing.assert_allclose(air["NTU"], design.NTU*(np.array([6, 9, 12])/9.0)**0.6, rtol=1e-8)
    with pytest.raises(TypeError, match="not C"):
        design.off_design("water", C=Quantity([1000.0], "W/K"))
    steps = scaled.steps()
    steps.markdown()
    assert float(steps.values["Me"]) == pytest.approx(float(scaled.points[-1].NTU), rel=1e-9)
    assert [formula.id for formula in scaled.formulas] == ["merkel_number", "coefficient_flow_factor"]


# ---------------------------------------------------------------------- coil

def coil(air=1.2):
    found = CoolingCoil()
    found.air(Quantity(air, "kg/s"), Quantity(27, "degC"), relative_humidity=0.5)
    found.coolant(m_dot=Quantity(1.0, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(7, "degC"))
    return found


def test_a_coil_as_the_air_flow_changes():
    design = coil().solve(hA_air=Quantity(2500, "W/K"), hA_coolant=Quantity(6000, "W/K"))
    flows = [0.6, 1.2, 1.5]
    held = design.off_design("air", m_dot=Quantity(flows, "kg/s"))
    scaled = design.off_design("air", m_dot=Quantity(flows, "kg/s"), flow_exponent=0.6)
    for flow, same, changed in zip(flows, held.points, scaled.points):
        by_hand = coil(flow).solve(hA_air=Quantity(2500.0, "W/K"), hA_coolant=Quantity(6000.0, "W/K"))
        assert SI(same.q, "W") == pytest.approx(SI(by_hand.q, "W"), rel=1e-9)
        by_hand = coil(flow).solve(hA_air=Quantity(2500.0*(flow/1.2)**0.6, "W/K"), hA_coolant=Quantity(6000.0, "W/K"))
        assert SI(changed.q, "W") == pytest.approx(SI(by_hand.q, "W"), rel=1e-9)
    assert SI(scaled["q"], "W")[1] == pytest.approx(SI(design.q, "W"), rel=1e-9)
    # the coolant's side, by its heat capacity rate
    coolant = design.off_design("coolant", C=Quantity([2000.0, 4190.0, 8000.0], "W/K"), flow_exponent=0.8)
    assert SI(coolant["q"], "W")[1] == pytest.approx(SI(design.q, "W"), rel=1e-9)
    by_hand = coil().coolant(C=Quantity(8000.0, "W/K"), T_in=Quantity(7, "degC")).solve(hA_air=Quantity(2500.0, "W/K"), hA_coolant=Quantity(6000.0*(8000/4190)**0.8, "W/K"))
    assert SI(coolant["q"], "W")[2] == pytest.approx(SI(by_hand.q, "W"), rel=1e-9)
    colder = design.off_design("coolant", T_in=Quantity([5, 7, 9], "degC"))
    assert np.all(np.diff(SI(colder["q"], "W")) < 0) and np.all(np.diff(SI(colder["condensate"], "kg/s")) < 0)
    steps = scaled.steps()
    steps.markdown()
    assert SI(steps.values["hA_a"], "W/K") == pytest.approx(2500.0*(1.5/1.2)**0.6, rel=1e-9)
    other = coolant.steps()
    other.markdown()
    assert SI(other.values["hA_c"], "W/K") == pytest.approx(6000.0*(8000/4190)**0.8, rel=1e-9)


# -------------------------------------------------------- evaporative cooler

def cooler(wet_bulb=24.0, water=2.0):
    found = EvaporativeCooler()
    found.air(Quantity(3, "kg/s"), Quantity(32, "degC"), wet_bulb_temperature=Quantity(wet_bulb, "degC"))
    found.water(Quantity(water, "kg/s"))
    found.fluid(T=Quantity(40, "degC"))
    return found


def test_an_evaporative_condenser_off_its_design_point():
    design = cooler().solve(UA=Quantity(9, "kW/K"), KA=Quantity(4, "kg/s"))
    curves = design.off_design("air", wet_bulb_temperature=Quantity([18, 24, 28], "degC"))
    for wet_bulb, point in zip([18.0, 24.0, 28.0], curves.points):
        by_hand = cooler(wet_bulb).solve(UA=Quantity(9000.0, "W/K"), KA=Quantity(4.0, "kg/s"))
        assert SI(point.q, "W") == pytest.approx(SI(by_hand.q, "W"), rel=1e-9)
    # a condenser rejects less heat on a humid day
    assert np.all(np.diff(SI(curves["q"], "W")) < 0) and np.all(np.diff(SI(curves["water.T"], "K")) > 0)
    hotter = design.off_design("fluid", T=Quantity([35, 40, 45], "degC"))
    assert np.all(np.diff(SI(hotter["q"], "W")) > 0) and SI(hotter["q"], "W")[1] == pytest.approx(SI(design.q, "W"), rel=1e-9)
    air = design.off_design("air", m_dot=Quantity([2, 3, 4], "kg/s"), flow_exponent=0.9)
    by_hand = cooler().air(Quantity(4, "kg/s"), Quantity(32, "degC"), wet_bulb_temperature=Quantity(24, "degC")).solve(
        UA=Quantity(9000.0, "W/K"), KA=Quantity(4.0*(4/3)**0.9, "kg/s"))
    assert SI(air["q"], "W")[2] == pytest.approx(SI(by_hand.q, "W"), rel=1e-9)
    steps = air.steps()
    steps.markdown()
    assert SI(steps.values["KA"], "kg/s") == pytest.approx(4.0*(4/3)**0.9, rel=1e-9)
    # the water's flow rate changes both conductances: a function says how
    with pytest.raises(TypeError, match="more than one conductance"):
        design.off_design("water", m_dot=Quantity([1, 2], "kg/s"), flow_exponent=1/3)
    size = lambda flow: {"UA": Quantity(9000.0*(SI(flow, "kg/s")/2)**(1/3), "W/K"),    # noqa: E731
                         "KA": Quantity(4.0*(SI(flow, "kg/s")/2)**0.15, "kg/s")}
    water = design.off_design("water", m_dot=Quantity([1, 2, 3], "kg/s"), size=size)
    by_hand = cooler(water=3.0).solve(UA=Quantity(9000.0*1.5**(1/3), "W/K"), KA=Quantity(4.0*1.5**0.15, "kg/s"))
    assert SI(water["q"], "W")[2] == pytest.approx(SI(by_hand.q, "W"), rel=1e-9)
    assert "the function given as size" in water.steps().source
    with pytest.raises(TypeError, match="stays at one temperature"):
        design.off_design("fluid", C=Quantity([1000.0], "W/K"))


# --------------------------------------------------------------------- wheel

def wheel(T=35.0):
    found = EnthalpyWheel()
    found.supply(Quantity(1.2, "kg/s"), Quantity(T, "degC"), relative_humidity=0.5)
    found.exhaust(Quantity(1.0, "kg/s"), Quantity(24, "degC"), relative_humidity=0.5)
    return found


def test_a_wheel_keeps_its_rated_effectivenesses():
    design = wheel().solve(sensible=0.75, latent=0.70)
    temperatures = [28.0, 32.0, 35.0, 40.0]
    curves = design.off_design("supply", T_in=Quantity(temperatures, "degC"))
    for T, point in zip(temperatures, curves.points):
        by_hand = wheel(T).solve(sensible=0.75, latent=0.70)
        assert SI(point.supply.T_out, "K") == pytest.approx(SI(by_hand.supply.T_out, "K"), abs=1e-10)
        assert SI(point.q, "W") == pytest.approx(SI(by_hand.q, "W"), rel=1e-10)
    assert np.shape(curves["supply.humidity_ratio_out"]) == (4,)
    assert np.all(np.diff(SI(curves["q"], "W")) > 0)
    drier = design.off_design("supply", humidity_ratio=[0.008, 0.012, 0.016])
    assert np.all(np.diff(SI(drier["q_latent"], "W")) > 0)
    np.testing.assert_allclose(SI(drier["supply.T_out"], "K"), SI(design.supply.T_out, "K"), rtol=1e-12)
    rated = design.off_design("supply", m_dot=Quantity([0.6, 1.2], "kg/s"),
                              size=lambda flow: {"sensible": 0.9 - 0.125*SI(flow, "kg/s"), "latent": 0.70})
    assert SI(rated["supply.T_out"], "K")[1] == pytest.approx(SI(design.supply.T_out, "K"), abs=1e-10)
    with pytest.raises(TypeError, match="not flow_exponent"):
        design.off_design("supply", flow_exponent=[0.8])
    shown = curves.steps().markdown()
    assert "keeps its size" in shown and "supply air's inlet temperature" in shown and "| 28 |" in shown


# ------------------------------------------------------------------- showing

def test_the_table_lists_each_value():
    curves = sized().off_design("cold", m_dot=FLOWS, resistance_share=0.6, flow_exponent=0.8)
    lines = curves.table().splitlines()
    assert len(lines) == 6
    for head in ("cold stream's mass flow rate (kg/s)", "heat rate (kW)", "hot outlet (°C)", "cold outlet (°C)",
                 "effectiveness", "UA (W/K)"):
        assert head in lines[0]
    # the exchanger's own heat rate: what its inputs do to it cancels there, to first order
    assert lines[3].split()[:2] == ["1.5", "150.00000"]
    chosen = curves.table("q", "NTU").splitlines()
    assert "transfer units" in chosen[0] and "hot outlet" not in chosen[0] and chosen[1].count("±") == 2
    assert curves._repr_markdown_().count("\n") == 6 and "| 1.5 | 150.00000 ± " in curves._repr_markdown_()
    assert repr(curves).startswith("OffDesign(HeatExchanger(shell and tube") and "cold stream's m_dot, 5 values" in repr(curves)


def test_the_plot_marks_the_design_point():
    import matplotlib
    matplotlib.use("Agg")
    design = sized()
    curves = design.off_design("cold", m_dot=Quantity(np.linspace(0.5, 3, 11), "kg/s"), resistance_share=0.6, flow_exponent=0.8)
    ax = curves.plot()
    assert [line.get_label() for line in ax.get_lines()] == ["heat rate", "design"]
    assert ax.get_xlabel() == "Cold stream's mass flow rate (kg/s)" and ax.get_ylabel() == "Heat rate (kW)"
    marker = ax.get_lines()[1]
    assert marker.get_xdata()[0] == pytest.approx(1.5) and marker.get_ydata()[0] == pytest.approx(150.0)
    both = curves.plot("hot.T_out", "cold.T_out")
    assert [line.get_label() for line in both.get_lines()][:2] == ["hot outlet", "cold outlet"]
    assert both.get_ylabel() == "Temperature (°C)" and len(both.get_lines()) == 4
    assert both.get_lines()[2].get_ydata()[0] == pytest.approx(SI(design.hot.T_out, "degC"))
    in_kelvin = curves.plot("hot.T_out", y_units="K", x_units="g/s")
    assert "(K)" in in_kelvin.get_ylabel() and in_kelvin.get_lines()[0].get_xdata()[0] == pytest.approx(500.0)
    assert in_kelvin.get_lines()[1].get_ydata()[0] == pytest.approx(SI(design.hot.T_out, "K"))
    with pytest.raises(ValueError, match="the same units"):
        curves.plot("q", "hot.T_out")
    # on axes that are given, and without color
    drawn = curves.plot("effectiveness", ax=both)
    assert drawn is both
    kj.styles.no_color = True
    try:
        plain = curves.plot("hot.T_out", "cold.T_out")
        assert [line.get_linestyle() for line in plain.get_lines()[:2]] == ["-", "--"]
        assert len({line.get_color() for line in plain.get_lines()[:2]}) == 1
    finally:
        kj.styles.no_color = False
    # a tower's curve against the wet-bulb temperature, the design's found from its air
    wet = CoolingTower().water(Quantity(10, "kg/s"), Quantity(40, "degC")).air(
        Quantity(9, "kg/s"), Quantity(30, "degC"), relative_humidity=0.5).solve(T_out=Quantity(28, "degC"))
    ax = wet.off_design("air", wet_bulb_temperature=Quantity([14, 20, 26], "degC")).plot()
    assert ax.get_xlabel() == "Air's wet-bulb temperature (°C)" and ax.get_ylabel() == "Water outlet (°C)"
    assert ax.get_lines()[1].get_ydata()[0] == pytest.approx(28.0, abs=1e-6)
    assert 21 < ax.get_lines()[1].get_xdata()[0] < 23


@pytest.mark.parametrize("name", ["m_dot", "C"])
def test_the_steps_reach_the_curves_answer(name):
    design = sized()
    values = FLOWS if name == "m_dot" else Quantity(FLOWS.magnitude*4.18, "kW/K")
    curves = design.off_design("cold", resistance_share=0.6, flow_exponent=0.8, **{name: values})
    steps = curves.steps()
    shown = steps.markdown()
    assert SI(steps.values["UA"], "W/K") == pytest.approx(SI(curves.points[-1].UA, "W/K"), rel=1e-9)
    assert r"\frac" in shown and "keeps its size" in shown and "| 1.5 | 150.00" in shown.replace("6.27", "1.5")
    assert "heat rate | " in shown and str(curves.points[-1].q.to("kW")) in shown
    first = curves.steps(point=0)
    first.markdown()
    assert SI(first.values["UA"], "W/K") == pytest.approx(SI(curves.points[0].UA, "W/K"), rel=1e-9)
    assert [formula.id for formula in curves.formulas][-2:] == ["off_design_conductance", "coefficient_flow_factor"]
    assert curves.formulas[0] in design.formulas


def test_the_steps_of_curves_at_a_held_size_and_of_many_values():
    design = sized()
    held = design.off_design("hot", T_in=Quantity(np.linspace(90, 150, 31), "degC"))
    assert held.formulas == design.formulas
    shown = held.steps().markdown()
    assert "only the hot stream's inlet temperature changes" in shown and "12 of the 31 values" in shown
    # a table of the four results at one value, and one of 12 of the values
    assert shown.count("\n| ") == (2 + 4) + (2 + 12) and "| 90 |" in shown and "| 150 |" in shown
    # every step of the exchanger at one value
    assert "keeps its size" not in held.points[0].steps().markdown()


def test_a_line_of_a_cell_that_ends_in_curves_shows_their_steps(caplog):
    curves = sized().off_design("cold", m_dot=FLOWS, resistance_share=0.6, flow_exponent=0.8)
    with caplog.at_level(logging.WARNING):
        in_cell = _Lines(None, namespace=dict(curves=curves), input_string="curves", execute=True).cell_output
        made = _Lines(None, namespace=dict(hx=sized(), FLOWS=FLOWS), execute=True,
                      input_string="hx.off_design('cold', m_dot=FLOWS, resistance_share=0.6, flow_exponent=0.8)").cell_output
    assert not caplog.records
    assert in_cell == curves.steps().markdown() == made


# ------------------------------------------------------------- the formulas

def test_the_new_formulas_are_in_the_library_with_a_figure():
    for name in ("coefficient_flow_factor", "off_design_conductance"):
        formula = getattr(F, name)
        assert formula.id == name and formula.figures and formula.figures[0].file == f"figures/{name}.svg"
        assert "heat exchanger" in str(formula.applies_to)
    assert math.isclose(float(F.coefficient_flow_factor(mdot=Quantity(3, "kg/s"), mdot_d=Quantity(3, "kg/s"), n=0.6)), 1.0)
