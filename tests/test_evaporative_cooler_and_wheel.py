"""
kj.exchangers.EvaporativeCooler and kj.exchangers.EnthalpyWheel.

The cooler is checked against a worked example in its source (Erens and
Dreyer, 1989), against the closed form it has when the water stays at one
temperature, against the same balances integrated another way, and by its
energy balances. The wheel is checked by its balances of water and of
energy, and by the standard's effectivenesses worked back from its leaving
states. The steps of both reach the tools' own answers.
"""

import logging
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

import kilojoule as kj
from kilojoule import Quantity
from kilojoule import formulas as F
from kilojoule.display._steps import _Lines
from kilojoule.exchangers import EnthalpyWheel, EvaporativeCooler

AIR = kj.humidair.Properties()


def number(value):
    """A humidity ratio or another ratio as a float, whatever units of mass it carries"""
    return float(getattr(value, "magnitude", value))


def saturated(T):
    """Saturated air's enthalpy at T (K), J per kg of dry air"""
    return float(AIR.specific_enthalpy(temperature=Quantity(T, "K"), relative_humidity=1.0).to("J/kg").magnitude)


def condenser(m_w=4.5, T=35.0):
    cooler = EvaporativeCooler()
    cooler.fluid(T=Quantity(T, "degC"))
    cooler.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
    cooler.water(m_dot=Quantity(m_w, "kg/s"))
    return cooler


def fluid_cooler(flow="down"):
    cooler = EvaporativeCooler()
    cooler.fluid(m_dot=Quantity(2.778, "kg/s"), c_p=Quantity(4.1795, "kJ/kg/K"), T_in=Quantity(50, "degC"), flow=flow)
    cooler.air(m_dot=Quantity(6.008, "kg/s"), T_in=Quantity(28, "degC"), wet_bulb_temperature=Quantity(23.71, "degC"))
    cooler.water(m_dot=Quantity(4.5833, "kg/s"))
    return cooler


# ------------------------------------------------------- evaporative cooler

def test_the_sources_worked_example():
    """Erens and Dreyer's vertical cooler (their second example): 13 rows of
    20 tubes, 34.0 mm outside and 27.6 mm inside, 1.385 m long, in a
    casing 1.395 m wide; 6.008 kg/s of air at 28 C and a wet bulb of
    23.71 C, 4.5833 kg/s of spray water, and 2.778 kg/s of process water
    entering at 50 C. Their Merkel solution gives 180.685 kW.

    The film and mass transfer coefficients are the library's two Mizushina
    formulas. The paper does not say how it found the coefficient inside the
    tubes, the wall's conductivity or any fouling: here they are
    Gnielinski's, steel and none, which is why the agreement is to 1 % and
    not closer."""
    d_o, d_i, width, length, across, rows = 0.034, 0.0276, 1.395, 1.385, 20, 13
    m_a, m_w, m_p = 6.008, 4.5833, 2.778
    water = kj.realfluid.Properties("Water")
    look = lambda name, units, T: getattr(water, name)(T=Quantity(T, "degC"), p=Quantity(1, "atm")).to(units)  # noqa: E731
    area = math.pi*d_o*length*across*rows
    # the water film: its flow down one side of a tube, per length
    loading = Quantity(m_w/(2*across*length), "kg/m/s")
    h_w = F.get("mizushina_film_coefficient")(Gamma_w=loading, d_o=Quantity(d_o, "m")).to("W/m^2/K").magnitude
    Re_w = float((4*loading/look("mu", "Pa*s", 30)).to(""))
    # the air, through the narrowest section between the tubes
    Re_a = m_a/(length*(width - across*d_o))*d_o/1.86e-5
    Ka = F.get("mizushina_evaporative_mass_transfer")(Re_a=Re_a, Re_w=Re_w, d_o=Quantity(d_o, "m")).to("kg/m^3/s").magnitude
    volume = width*length*rows*(width/across)*math.sin(math.radians(60))
    # inside the tubes
    rho, mu, k, Pr, c_p = (look(name, units, 42).magnitude for name, units in (
        ("rho", "kg/m^3"), ("mu", "Pa*s"), ("k", "W/m/K"), ("Pr", ""), ("c_p", "J/kg/K")))
    Re = rho*(m_p/(rho*across*math.pi*d_i**2/4))*d_i/mu
    f = float(F.get("petukhov_friction_factor")(Re_D=Re))
    h_p = float(F.get("gnielinski")(Re_D=Re, Pr=Pr, f=f))*k/d_i
    U = 1/(d_o/(d_i*h_p) + d_o*math.log(d_o/d_i)/(2*45.0) + 1/h_w)

    cooler = EvaporativeCooler()
    cooler.fluid(m_dot=Quantity(m_p, "kg/s"), c_p=Quantity(c_p, "J/kg/K"), T_in=Quantity(50, "degC"))
    cooler.air(m_dot=Quantity(m_a, "kg/s"), T_in=Quantity(28, "degC"), wet_bulb_temperature=Quantity(23.71, "degC"))
    cooler.water(m_dot=Quantity(m_w, "kg/s"))
    cooler.solve(UA=Quantity(U*area, "W/K"), KA=Quantity(Ka*volume, "kg/s"))
    assert cooler.q.to("kW").magnitude == pytest.approx(180.685, rel=0.01)
    # the water comes back to the sprays between the wet bulb and the fluid's outlet, warmest part of the way down
    assert 23.71 < cooler.water.T.to("degC").magnitude < cooler.water.T_max.to("degC").magnitude < 50


def test_the_coolers_energy_balances():
    cooler = fluid_cooler().solve(UA=Quantity(30.8, "kW/K"), KA=Quantity(5.41, "kg/s"))
    q = cooler.q.magnitude
    # what the fluid loses, the air gains
    assert q == pytest.approx(2.778*4179.5*(50 + 273.15 - cooler.fluid.T_out.magnitude), rel=1e-6)
    h_in = float(AIR.specific_enthalpy(temperature=Quantity(28, "degC"), wet_bulb_temperature=Quantity(23.71, "degC")).to("J/kg").magnitude)
    assert q == pytest.approx(6.008*(cooler.air.h_out.magnitude - h_in), rel=1e-9)
    # the water returns to the top as it left the bottom, and the heat passed through the tubes adds up to q
    profile = cooler.profile
    T_p, T_w, x = (profile[name].magnitude for name in ("T_fluid", "T_water", "x"))
    assert T_w[0] == pytest.approx(T_w[-1], abs=1e-6)
    through = np.sum(30800.0*((T_p - T_w)[1:] + (T_p - T_w)[:-1])/2*np.diff(x))
    assert through == pytest.approx(q, rel=1e-4)
    assert 0 < cooler.effectiveness < 1 and cooler.evaporation.magnitude > 0


def test_water_at_one_temperature_has_a_closed_form():
    """With a great deal of water its temperature hardly changes down the
    coil, and the condenser's heat rate is where U A (T_c - T_w) equals what
    the air takes from water at T_w: m_a (h_s(T_w) - h_in)(1 - exp(-K A/m_a))"""
    UA, KA, m_a, T_c = 30000.0, 5.4, 6.0, 35 + 273.15
    cooler = condenser(m_w=4.5e4).solve(UA=Quantity(UA, "W/K"), KA=Quantity(KA, "kg/s"))
    h_in = float(AIR.specific_enthalpy(temperature=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC")).to("J/kg").magnitude)
    T_w = brentq(lambda T: UA*(T_c - T) - m_a*(saturated(T) - h_in)*(1 - math.exp(-KA/m_a)), 297.0, T_c)
    assert cooler.water.T.magnitude == pytest.approx(T_w, abs=2e-3)
    assert cooler.water.T_max.magnitude - cooler.water.T.magnitude < 1e-3
    assert cooler.q.magnitude == pytest.approx(UA*(T_c - T_w), rel=1e-4)
    # with less water its temperature rises and falls down the coil
    usual = condenser().solve(UA=Quantity(UA, "W/K"), KA=Quantity(KA, "kg/s"))
    assert usual.water.T_max.magnitude - usual.water.T.magnitude > 0.3
    assert usual.q.magnitude == pytest.approx(cooler.q.magnitude, rel=0.02)


@pytest.mark.parametrize("flow", ["down", "up"])
def test_the_same_balances_integrated_another_way(flow):
    """Marching from the top of the coil with a guessed water temperature
    and air enthalpy there, corrected until the air enters as it should at
    the bottom and the water returns as it left"""
    UA, KA, m_a, m_w, C, T_in = 30800.0, 5.41, 6.008, 4.5833, 2.778*4179.5, 50 + 273.15
    cooler = fluid_cooler(flow).solve(UA=Quantity(UA, "W/K"), KA=Quantity(KA, "kg/s"))
    h_in = float(AIR.specific_enthalpy(temperature=Quantity(28, "degC"), wet_bulb_temperature=Quantity(23.71, "degC")).to("J/kg").magnitude)
    sign = 1.0 if flow == "up" else -1.0

    def march(T_p0, h_a0, T_w0):
        def along(x, y):
            T_p, h_a, T_w = y
            from_tubes, to_air = UA*(T_p - T_w), KA*(saturated(T_w) - h_a)
            return [sign*from_tubes/C, -to_air/m_a, (from_tubes - to_air)/(m_w*4186.0)]
        return solve_ivp(along, (0.0, 1.0), [T_p0, h_a0, T_w0], rtol=1e-9, atol=1e-9).y[:, -1]

    def missed(guess):
        T_p0 = T_in if flow == "down" else guess[2]
        T_p, h_a, T_w = march(T_p0, guess[0]*1e3, guess[1])
        closing = [h_a/1e3 - h_in/1e3, T_w - guess[1]]
        return closing + ([T_p - T_in] if flow == "up" else [guess[2] - T_p])

    start = [cooler.air.h_out.magnitude/1e3*0.99, cooler.water.T.magnitude + 0.3, cooler.fluid.T_out.magnitude + 0.3]
    h_top, T_w, T_other = fsolve(missed, start, xtol=1e-11)
    assert cooler.water.T.magnitude == pytest.approx(T_w, abs=2e-3)
    assert cooler.air.h_out.magnitude == pytest.approx(h_top*1e3, rel=1e-5)
    assert cooler.fluid.T_out.magnitude == pytest.approx(T_other, abs=2e-3)


def test_the_air_side_as_a_convection_conductance():
    """hA_air stands for K A through a Lewis number of 1: K A is it over the
    humid air's specific heat"""
    by_mass = condenser().solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
    c_m = 1006 + 1860*number(AIR.humidity_ratio(temperature=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC")))
    by_heat = condenser().solve(UA=Quantity(30, "kW/K"), hA_air=Quantity(5.4*c_m, "W/K"))
    assert by_heat.q.magnitude == pytest.approx(by_mass.q.magnitude, rel=2e-3)


def test_a_bigger_cooler_does_more_and_never_more_than_the_air_can_carry():
    small = condenser().solve(UA=Quantity(10, "kW/K"), KA=Quantity(2, "kg/s"))
    large = condenser().solve(UA=Quantity(300, "kW/K"), KA=Quantity(60, "kg/s"))
    huge = condenser().solve(UA=Quantity(3000, "kW/K"), KA=Quantity(600, "kg/s"))
    assert small.q.magnitude < large.q.magnitude < huge.q.magnitude
    assert huge.q.magnitude == pytest.approx(large.q.magnitude, rel=0.02)
    # however large, the air below cools the water that comes back to the sprays, so the air leaves
    # short of saturation at the condensing temperature
    assert 0.8 < huge.effectiveness < 1.0
    assert huge.water.T.magnitude < huge.air.T_out.magnitude < 35 + 273.15
    assert huge.water.T_max.to("degC").magnitude == pytest.approx(35.0, abs=0.05)


def test_a_cooler_that_makes_no_sense():
    cooler = EvaporativeCooler()
    with pytest.raises(TypeError, match="say what the fluid, the water and the air are first"):
        cooler.solve(UA=Quantity(1.0, "W/K"), KA=Quantity(1.0, "kg/s"))
    with pytest.raises(RuntimeError, match="solve the cooler first"):
        cooler.q
    cooler = condenser()
    with pytest.raises(TypeError, match="KA or hA_air"):
        cooler.solve(UA=Quantity(1.0, "W/K"))
    with pytest.raises(TypeError, match="KA or hA_air"):
        cooler.solve(UA=Quantity(1.0, "W/K"), KA=Quantity(1.0, "kg/s"), hA_air=Quantity(1.0, "W/K"))
    with pytest.raises(ValueError, match="positive"):
        cooler.solve(UA=Quantity(-1.0, "W/K"), KA=Quantity(1.0, "kg/s"))
    with pytest.raises(ValueError, match="'down' or 'up'"):
        cooler.fluid(C=Quantity(1000.0, "W/K"), T_in=Quantity(320.0, "K"), flow="sideways")
    with pytest.raises(ValueError, match="wet-bulb"):
        condenser(T=20.0).solve(UA=Quantity(1000.0, "W/K"), KA=Quantity(1.0, "kg/s"))
    assert repr(condenser()) == "EvaporativeCooler(condenser)" and repr(fluid_cooler()) == "EvaporativeCooler(fluid cooler)"


def test_the_cooler_names_its_formulas_and_shows_its_steps(caplog):
    cooler = condenser().solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
    assert [formula.id for formula in cooler.formulas] == ["evaporative_cooler_film_balance", "enthalpy_potential_heat_flux"]
    assert [citation.short for citation in cooler.formulas[0].citations][0].startswith("Erens and Dreyer (1989)")
    shown = cooler.steps().markdown()
    assert "K" in shown and "h_{s,w}" in shown and "heat rate" in shown and "water evaporated" in shown
    assert "fluid outlet" not in shown and "fluid outlet" in fluid_cooler().solve(UA=Quantity(30800.0, "W/K"), KA=Quantity(5.41, "kg/s")).steps().markdown()
    with caplog.at_level(logging.WARNING):
        in_cell = _Lines(None, namespace=dict(cooler=cooler), input_string="cooler", execute=True).cell_output
    assert not caplog.records and in_cell == shown
    assert "evaporative condenser" in cooler.table() and "KA = (5.40 ± 0.06) kg/s" in cooler.table()


def test_the_coolers_plot():
    import matplotlib
    matplotlib.use("Agg")
    ax = fluid_cooler().solve(UA=Quantity(30800.0, "W/K"), KA=Quantity(5.41, "kg/s")).plot()
    assert [line.get_label() for line in ax.get_lines()] == ["fluid in the tubes", "water film",
                                                             "saturated air with the air's enthalpy"]
    assert "°C" in ax.get_ylabel()


# ------------------------------------------------------------ enthalpy wheel

def wheel(supply=1.2, exhaust=1.0):
    found = EnthalpyWheel()
    found.supply(m_dot=Quantity(supply, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
    found.exhaust(m_dot=Quantity(exhaust, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
    return found


@pytest.mark.parametrize("flows", [(1.2, 1.0), (1.0, 1.0), (0.8, 1.0)])
def test_the_wheels_leaving_states_give_back_its_effectivenesses(flows):
    solved = wheel(*flows).solve(sensible=0.75, latent=0.70)
    m_s, m_e = flows
    smallest = min(flows)
    lookup = lambda name, T, **given: number(getattr(AIR, name)(temperature=Quantity(T, "degC"), **given))  # noqa: E731
    omega_1, omega_3 = lookup("humidity_ratio", 35, relative_humidity=0.5), lookup("humidity_ratio", 24, relative_humidity=0.5)
    T_2, omega_2 = solved.supply.T_out.to("degC").magnitude, number(solved.supply.humidity_ratio_out)
    # the standard's Equation C1, on temperatures and on humidity ratios
    assert m_s*(35 - T_2)/(smallest*(35 - 24)) == pytest.approx(0.75)
    assert m_s*(omega_1 - omega_2)/(smallest*(omega_1 - omega_3)) == pytest.approx(0.70)
    # what the supply air gives, the exhaust air takes: water and energy
    omega_4, T_4 = number(solved.exhaust.humidity_ratio_out), solved.exhaust.T_out
    assert m_e*(omega_4 - omega_3) == pytest.approx(m_s*(omega_1 - omega_2)) == pytest.approx(solved.moisture.magnitude)
    h = lambda T, omega: float(AIR.specific_enthalpy(temperature=T, humidity_ratio=omega).to("J/kg").magnitude)  # noqa: E731
    h_1, h_2 = h(Quantity(35, "degC"), omega_1), h(solved.supply.T_out, omega_2)
    h_3, h_4 = h(Quantity(24, "degC"), omega_3), h(T_4, omega_4)
    assert m_e*(h_4 - h_3) == pytest.approx(m_s*(h_1 - h_2), rel=1e-9) == pytest.approx(solved.q.magnitude, rel=1e-9)
    assert solved.effectiveness == pytest.approx(m_s*(h_1 - h_2)/(smallest*(h_1 - h_3)))
    # the total lies between the sensible and the latent, and the two parts add up
    assert 0.70 < solved.effectiveness < 0.75
    assert solved.q_sensible.magnitude + solved.q_latent.magnitude == pytest.approx(solved.q.magnitude)
    assert solved.q_sensible.magnitude > 0 and solved.q_latent.magnitude > 0


def test_a_wheel_without_a_desiccant_and_a_wheel_in_winter():
    heat_only = wheel().solve(sensible=0.75)
    assert heat_only.moisture.magnitude == 0 and heat_only.q_latent.magnitude == pytest.approx(0, abs=1e-6)
    assert number(heat_only.supply.humidity_ratio_out) == pytest.approx(number(AIR.humidity_ratio(temperature=Quantity(35, "degC"), relative_humidity=0.5)))
    assert heat_only.supply.relative_humidity_out > 0.5      # cooled at the same humidity ratio
    winter = EnthalpyWheel()
    winter.supply(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(-5, "degC"), relative_humidity=0.6)
    winter.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(21, "degC"), humidity_ratio=0.006)
    winter.solve(sensible=0.7, latent=0.6)
    # the supply air is the one warmed and humidified, so what it gives is negative
    assert winter.q.magnitude < 0 and winter.moisture.magnitude < 0
    assert winter.supply.T_out.to("degC").magnitude == pytest.approx(-5 + 0.7*26)
    assert winter.exhaust.T_out.magnitude < 294.15


def test_a_stream_that_would_leave_past_saturation_is_warned_about():
    cold = EnthalpyWheel()
    cold.supply(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(-20, "degC"), relative_humidity=0.8)
    cold.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(22, "degC"), relative_humidity=0.5)
    with pytest.warns(RuntimeWarning, match="exhaust air would leave the wheel past saturation"):
        cold.solve(sensible=0.8)
    assert cold.exhaust.relative_humidity_out == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wheel().solve(sensible=0.75, latent=0.7)


def test_a_wheel_that_makes_no_sense():
    found = EnthalpyWheel()
    with pytest.raises(TypeError, match="supply\\(...\\), exhaust"):
        found.solve(sensible=0.7)
    with pytest.raises(TypeError, match="one of them"):
        found.supply(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(300.0, "K"))
    with pytest.raises(TypeError, match="one of them"):
        found.supply(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(300.0, "K"), relative_humidity=0.5, humidity_ratio=0.01)
    with pytest.raises(ValueError, match="positive"):
        found.exhaust(m_dot=Quantity(0.0, "kg/s"), T_in=Quantity(300.0, "K"), relative_humidity=0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        wheel().solve(sensible=1.2)
    with pytest.raises(RuntimeError, match="solve the wheel first"):
        wheel().q


@pytest.mark.parametrize("flows", [(1.2, 1.0), (0.8, 1.0)])
def test_the_steps_of_a_wheel_reach_its_answer(flows):
    solved = wheel(*flows).solve(sensible=0.75, latent=0.70)
    steps = solved.steps()
    shown = steps.markdown()
    found = steps.values
    assert found["T_2"].to("K").magnitude == pytest.approx(solved.supply.T_out.magnitude, abs=1e-9)
    assert number(found["omega_2"]) == pytest.approx(number(solved.supply.humidity_ratio_out))
    assert number(found["omega_4"]) == pytest.approx(number(solved.exhaust.humidity_ratio_out))
    assert found["T_4"].to("K").magnitude == pytest.approx(solved.exhaust.T_out.magnitude, abs=1e-6)
    assert found["q"].to("W").magnitude == pytest.approx(solved.q.magnitude, rel=1e-9)
    assert float(found["epsilon_t"]) == pytest.approx(float(solved.effectiveness), rel=1e-9)
    assert ("m_dot_min = m_dot_e" in steps.source) == (flows[0] > flows[1])
    assert "(AHRI, 2018" in shown and r"\omega_{2}" in shown


def test_a_line_of_a_cell_that_ends_in_a_solved_wheel_shows_its_steps(caplog):
    found = wheel()
    with caplog.at_level(logging.WARNING):
        whole = _Lines(None, namespace=dict(wheel=found), input_string="wheel.solve(sensible=0.75, latent=0.70)", execute=True).cell_output
        brief = _Lines(None, namespace=dict(wheel=found), input_string="wheel  #[show=r]", execute=True).cell_output
    assert not caplog.records
    assert whole == found.steps().markdown() and r"\frac" in whole
    assert "T_{4}" in brief and len(brief) < len(whole)/2
    assert [formula.id for formula in found.formulas] == [
        "energy_recovery_sensible_effectiveness", "energy_recovery_latent_effectiveness", "energy_recovery_total_effectiveness"]
    assert "total 0.7187 ± 0.0060" in found.table()


# ------------------------------------------------------------- the formulas

def test_the_new_formulas_are_in_the_library_with_a_figure():
    for name, figure in (("enthalpy_potential_heat_flux", "evaporative_cooler"), ("evaporative_cooler_film_balance", "evaporative_cooler"),
                         ("mizushina_film_coefficient", "wetted_tubes"), ("mizushina_evaporative_mass_transfer", "wetted_tubes"),
                         ("energy_recovery_sensible_effectiveness", "energy_wheel"), ("energy_recovery_latent_effectiveness", "energy_wheel"),
                         ("energy_recovery_total_effectiveness", "energy_wheel")):
        assert [shown.file for shown in F.get(name).figures] == [f"figures/{figure}.svg"], name
    # the film balance is the heat from the tubes less the enthalpy-potential flux to the air
    to_air = F.get("enthalpy_potential_heat_flux")(K=Quantity(0.14, "kg/m^2/s"), h_sw=Quantity(123, "kJ/kg"), h_a=Quantity(71, "kJ/kg"))
    net = F.get("evaporative_cooler_film_balance")(U=Quantity(800, "W/m^2/K"), T_p=Quantity(45, "degC"), T_w=Quantity(34, "degC"),
                                                   K=Quantity(0.14, "kg/m^2/s"), h_sw=Quantity(123, "kJ/kg"), h_a=Quantity(71, "kJ/kg"))
    assert net.to("W/m^2").magnitude == pytest.approx(800*11 - to_air.to("W/m^2").magnitude)
    # Mizushina's film coefficient, as the source prints it: 2103 (Gamma/d_o)^(1/3) in SI units
    h_w = F.get("mizushina_film_coefficient")(Gamma_w=Quantity(0.5, "kg/m/s"), d_o=Quantity(25, "mm"))
    assert h_w.to("W/m^2/K").magnitude == pytest.approx(2103*(0.5/0.025)**(1/3))
    Ka = F.get("mizushina_evaporative_mass_transfer")(Re_a=5000, Re_w=300, d_o=Quantity(19.05, "mm"))
    assert Ka.to("kg/m^3/s").magnitude == pytest.approx(5.0278e-8*5000**0.9*300**0.15*0.01905**-2.6)
