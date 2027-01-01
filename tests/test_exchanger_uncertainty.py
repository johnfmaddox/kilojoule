"""The uncertainty of the exchanger tools' results: what they were given,
and the properties they look up, followed through to each of them"""

import math

import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule._uncertainty import _core
from kilojoule.exchangers import (CoolingCoil, CoolingTower, EnthalpyWheel, EvaporativeCooler, HeatExchanger, Passage,
                                  arrangement_effectiveness, correction_factor, transfer_units)


def size(value):
    """A value's uncertainty, in its own units; 0 where it has none"""
    spread = _core.spread_of(value)
    return 0.0 if spread is None else float(spread.size())


def exact(number, units):
    return Quantity(number, units, uncertainty=0)


def water_to_water(C_h=exact(4200, "W/K"), UA=exact(9000, "W/K"), T_h=exact(150, "degC"), arrangement="counterflow"):
    hx = HeatExchanger(arrangement)
    hx.hot(C=C_h, T_in=T_h)
    hx.cold(C=exact(6270, "W/K"), T_in=exact(20, "degC"))
    return hx.solve(UA=UA)


# ---------------------------------------------------------- what was given

def test_a_heat_rate_has_the_uncertainty_of_what_was_given():
    hx = water_to_water(C_h=Quantity(4200, "W/K", uncertainty=60), UA=Quantity(9000, "W/K", uncertainty=900))
    # by hand: the exchanger solved again with each of them raised and lowered, the changes added in quadrature
    q = lambda C=4200.0, UA=9000.0: water_to_water(exact(C, "W/K"), exact(UA, "W/K")).q.magnitude      # noqa: E731
    from_C, from_UA = (q(C=4260) - q(C=4140))/2, (q(UA=9900) - q(UA=8100))/2
    assert size(hx.q) == pytest.approx(math.hypot(from_C, from_UA), rel=1e-9)
    assert hx.q.magnitude == q()
    assert size(hx.UA) == pytest.approx(900) and size(hx.hot.C) == pytest.approx(60)
    assert size(hx.cold.C) == size(hx.hot.T_in) == 0


def test_exact_inputs_give_exact_results():
    hx = water_to_water()
    assert not any(size(value) for value in (hx.q, hx.UA, hx.effectiveness, hx.NTU, hx.F, hx.pinch, hx.hot.T_out))
    assert "±" not in hx.table()


def test_a_result_shares_its_causes_with_what_it_came_from():
    UA = Quantity(9000, "W/K", uncertainty=900)
    hx = water_to_water(UA=UA)
    assert size(hx.UA/UA) == pytest.approx(0, abs=1e-12)            # the same conductance, so nothing is left of it
    lost, gained = 4200*(hx.hot.T_in - hx.hot.T_out), 6270*(hx.cold.T_out - hx.cold.T_in)
    assert size(hx.q) > 1000
    assert size((lost - gained).to("delta_degC")) == pytest.approx(0, abs=size(hx.q)*1e-6)


@pytest.mark.parametrize("arrangement", ["counterflow", "parallel flow", "cross flow", "shell and tube"])
def test_the_steps_find_the_same_uncertainty(arrangement):
    hx = water_to_water(Quantity(4200, "W/K", uncertainty=60), Quantity(9000, "W/K", uncertainty=900), arrangement=arrangement)
    steps = hx.steps()
    steps.markdown()
    assert size(steps.values["q"].to("W")) == pytest.approx(size(hx.q), rel=2e-2)
    assert size(steps.values["epsilon"]) == pytest.approx(size(hx.effectiveness), rel=2e-2)


def test_sizing_and_fouling():
    fouling = Quantity(0.0002, "m^2*K/W", uncertainty=0.0001)
    hx = HeatExchanger("counterflow")
    hx.hot(C=exact(4200, "W/K"), T_in=exact(150, "degC"), T_out=Quantity(80, "degC", uncertainty=1))
    hx.cold(C=exact(6270, "W/K"), T_in=exact(20, "degC"))
    hx.solve()
    assert size(hx.q) == pytest.approx(4200) and size(hx.hot.T_out) == pytest.approx(1)     # the outlet as it was given
    assert size(hx.UA) > 0
    hx = HeatExchanger("counterflow")
    hx.hot(C=exact(4200, "W/K"), T_in=exact(150, "degC"))
    hx.cold(C=exact(6270, "W/K"), T_in=exact(20, "degC"))
    hx.solve(A=exact(10, "m^2"), U=exact(600, "W/m^2/K"), fouling=fouling)
    # 1/U_f = 1/U_c + R, so the cleanliness factor is 1/(1 + U_c R), and the extra area U_c R
    assert size(hx.cleanliness) == pytest.approx(0.06/1.12**2, rel=1e-2)
    assert size(hx.over_surface) == pytest.approx(0.06, rel=1e-2) and size(hx.U_clean) == 0


def test_the_functions_of_plain_numbers():
    NTU = Quantity(2.0, "", uncertainty=0.1)
    P = lambda N: arrangement_effectiveness("shell and tube", N, 0.8)      # noqa: E731
    found = P(NTU)
    assert size(found) == pytest.approx((P(2.1) - P(1.9))/2, rel=1e-9) and isinstance(P(2.0), float)
    # inverted, it gives the transfer units back with the uncertainty they had
    assert size(transfer_units("shell and tube", found, 0.8)) == pytest.approx(0.1, rel=1e-2)
    assert size(correction_factor("shell and tube", found, 0.8)) > 0


# ------------------------------------------------------- what was looked up

def test_the_properties_of_a_fluid_have_their_sources_uncertainty():
    water = kj.realfluid.Properties("Water")
    hx = HeatExchanger("counterflow")
    hx.hot(fluid=water, m_dot=exact(1, "kg/s"), T_in=exact(90, "degC"))
    hx.cold(C=exact(6270, "W/K"), T_in=exact(20, "degC"))
    hx.solve(UA=exact(5000, "W/K"))
    assert {cause.kind for cause in _core.spread_of(hx.q).shared} == {"property"}
    assert 0 < size(hx.q) < 0.01*hx.q.magnitude
    assert size(hx.hot.T_in) == 0               # it was given, not looked up
    assert size(hx.hot.h_in) == pytest.approx(size(water.h(T=exact(90, "degC"), p=exact(101325, "Pa")).to("J/kg")), rel=1e-6)


class Scaled:
    """A fluid whose enthalpies are all `factor` times another's"""

    def __init__(self, fluid, factor):
        self.fluid, self.factor = fluid, factor

    def h(self, **given):
        return self.fluid.h(**given)*self.factor

    def T(self, h=None, **given):
        return self.fluid.T(**given) if h is None else self.fluid.T(h=h/self.factor, **given)


@pytest.mark.parametrize("area", [0.7, 1.0])
def test_a_condensers_pinch_follows_the_refrigerants_heat_capacity(area):
    # the coefficients are the phases' own, so where the refrigerant boils and how far it is from it both count
    U = {"vapor": 400, "two-phase": 1500, "liquid": 700}
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")

    def condenser(fluid):
        hx = HeatExchanger("counterflow")
        hx.hot(fluid=fluid, m_dot=exact(0.05, "kg/s"), p=exact(1, "MPa"), T_in=exact(70, "degC"))
        hx.cold(fluid=water, m_dot=exact(0.4, "kg/s"), p=exact(1, "atm"), T_in=exact(20, "degC"))
        return hx.solve(A=exact(area, "m^2"), U=lambda hot, cold: exact(U[hot], "W/m^2/K"))
    hx = condenser(r134a)
    part = lambda value: next(change for cause, change in _core.spread_of(value).shared.items()      # noqa: E731
                              if cause.label == "heat capacity of R134a")
    of_h = part(hx.hot.h_in)/hx.hot.h_in.magnitude
    with _core.untracked():
        more, less = (condenser(Scaled(r134a, 1 + sign*of_h)) for sign in (1, -1))
    for result in ("q", "pinch", "UA"):
        by_hand = (getattr(more, result).magnitude - getattr(less, result).magnitude)/2
        assert part(getattr(hx, result)) == pytest.approx(by_hand, rel=5e-3), result
    by_hand = (more.hot.T_out.magnitude - less.hot.T_out.magnitude)/2
    assert part(hx.hot.T_out) == pytest.approx(by_hand, rel=5e-3)


def test_an_outlet_that_is_given_stays_as_it_was_given():
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
    hx = HeatExchanger("counterflow")
    hx.hot(fluid=r134a, m_dot=exact(0.05, "kg/s"), p=exact(1, "MPa"), T_in=exact(70, "degC"), x_out=0)
    hx.cold(fluid=water, m_dot=exact(0.4, "kg/s"), p=exact(1, "atm"), T_in=exact(20, "degC")).solve()
    saturated = r134a.T(p=exact(1, "MPa"), x=0).to("K")
    assert hx.hot.T_out.magnitude == pytest.approx(saturated.magnitude, rel=1e-12)
    assert size(hx.hot.T_out) == pytest.approx(size(saturated), rel=1e-3)
    hx.hot(fluid=r134a, m_dot=exact(0.05, "kg/s"), p=exact(1, "MPa"), T_in=exact(70, "degC"), T_out=exact(30, "degC")).solve()
    assert hx.hot.T_out.magnitude == 303.15 and size(hx.hot.T_out) == 0


def test_the_wheels_uncertainty_is_its_steps():
    wheel = EnthalpyWheel()
    wheel.supply(m_dot=Quantity(1.2, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
    wheel.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
    wheel.solve(sensible=0.75, latent=0.70)
    steps = wheel.steps()
    steps.markdown()
    assert size(steps.values["T_2"].to("K")) == pytest.approx(size(wheel.supply.T_out), rel=2e-2)
    assert size(steps.values["omega_2"]) == pytest.approx(size(wheel.supply.humidity_ratio_out), rel=2e-2)
    # the humidity ratio is in the humid air's own units, so it goes back into its properties
    air = kj.humidair.Properties()
    h = air.h(T=wheel.supply.T_out, omega=wheel.supply.humidity_ratio_out)
    assert h.to("J/kg").magnitude == pytest.approx(wheel.supply.h_out.magnitude, rel=1e-9)


def test_the_tools_with_humid_air_carry_what_they_were_given():
    tower = CoolingTower()
    tower.water(m_dot=Quantity(10, "kg/s", uncertainty=0.5), T_in=exact(40, "degC"))
    tower.air(m_dot=exact(9, "kg/s"), T_in=exact(30, "degC"), wet_bulb_temperature=exact(24, "degC"))
    tower.solve(NTU=Quantity(1.5, "", uncertainty=0.1))
    other = lambda m, NTU: (CoolingTower().water(m_dot=exact(m, "kg/s"), T_in=exact(40, "degC"))      # noqa: E731
                            .air(m_dot=exact(9, "kg/s"), T_in=exact(30, "degC"), wet_bulb_temperature=exact(24, "degC"))
                            .solve(NTU=NTU).water.T_out.magnitude)
    given = [change for cause, change in _core.spread_of(tower.water.T_out).shared.items() if cause.kind == "given"]
    by_hand = [(other(10.5, 1.5) - other(9.5, 1.5))/2, (other(10, 1.6) - other(10, 1.4))/2]
    assert sorted(given) == pytest.approx(sorted(by_hand), rel=1e-6)
    assert size(tower.approach) == pytest.approx(size(tower.water.T_out), rel=1e-9)       # the wet bulb is as it was given

    coil = CoolingCoil().air(m_dot=exact(2, "kg/s"), T_in=exact(27, "degC"), relative_humidity=0.5)
    coil.coolant(C=exact(6285, "W/K"), T_in=exact(6, "degC"))
    coil.solve(hA_air=Quantity(8, "kW/K", uncertainty=0.4), hA_coolant=exact(12, "kW/K"))
    assert size(coil.q) > 0 and size(coil.condensate) > 0 and size(coil.wet_fraction) > 0

    cooler = EvaporativeCooler().fluid(C=exact(11700, "W/K"), T_in=exact(50, "degC"))
    cooler.air(m_dot=exact(6, "kg/s"), T_in=exact(30, "degC"), wet_bulb_temperature=exact(24, "degC"))
    cooler.water(m_dot=exact(4.5, "kg/s"))
    cooler.solve(UA=Quantity(30, "kW/K", uncertainty=3), KA=exact(5.4, "kg/s"))
    assert size(cooler.q) > 1000 and "UA = (30 ± 3) kW/K" in cooler.table()


def test_a_passages_pressure_drop_has_the_friction_correlations_own():
    passage = Passage(D=exact(16, "mm"), L=exact(3, "m"), tubes=40)
    passage.solve(m_dot=exact(6, "kg/s"), rho=exact(992, "kg/m^3"), mu=exact(0.00065, "Pa*s"))
    assert {cause.kind for cause in _core.spread_of(passage.pressure_drop).shared} == {"correlation"}
    assert size(passage.f) == pytest.approx(0.15*passage.f.magnitude, rel=1e-2)        # the source's ±15 %
    laminar = passage.solve(m_dot=exact(0.1, "kg/s"), rho=exact(992, "kg/m^3"), mu=exact(0.00065, "Pa*s"))
    assert laminar.Re < 2300 and size(laminar.f) == 0                                   # 64/Re is exact


# ---------------------------------------------------------------- settings

def test_the_settings_say_what_is_followed():
    given = Quantity(9000, "W/K", uncertainty=900)
    hx = water_to_water(UA=given)
    with _core.following("off"):
        assert size(hx.q) == 0 and "±" not in hx.table()
    assert size(hx.q) > 0
    tower = CoolingTower().water(m_dot=exact(10, "kg/s"), T_in=exact(40, "degC"))
    tower.air(m_dot=exact(9, "kg/s"), T_in=exact(30, "degC"), relative_humidity=0.6)
    tower.solve(NTU=Quantity(1.5, "", uncertainty=0.1))
    with _core.following("quick"):              # a tower takes looking up hundreds of properties
        assert size(tower.q) == 0 and size(hx.q) > 0
        assert size(tower.air.humidity_ratio_in) > 0        # which its inlet doesn't
    assert size(tower.q) > 0


def test_solving_again_forgets_the_last_uncertainty():
    hx = water_to_water(UA=Quantity(9000, "W/K", uncertainty=900))
    before = size(hx.q)
    hx.solve(UA=exact(9000, "W/K"))
    assert before > 0 and size(hx.q) == 0
    hx.hot(C=Quantity(4200, "W/K", uncertainty=60), T_in=exact(150, "degC"))
    assert size(hx.hot.C) == pytest.approx(60)
    with pytest.raises(RuntimeError, match="solve"):
        hx.q


def test_monte_carlo_leaves_a_tool_to_first_order():
    with _core.following("monte-carlo"):
        hx = water_to_water(UA=Quantity(9000, "W/K", uncertainty=900))
        with pytest.warns(kj.UncertaintyWarning, match="the exchanger have their uncertainty to first order"):
            spread = _core.spread_of(hx.q)
        assert spread.draws is None and spread.linear
    assert size(hx.q) == pytest.approx(size(water_to_water(UA=Quantity(9000, "W/K", uncertainty=900)).q), rel=1e-9)


def test_a_poor_estimate_is_said_where_it_matters():
    import warnings

    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")

    def condenser():
        hx = HeatExchanger("counterflow")
        hx.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
        return hx.cold(fluid=water, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    held = condenser().solve(pinch=Quantity(3, "delta_degC"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "±" in held.table()          # the effectiveness is known to parts in a million, however it bends
    # one so large that the refrigerant all but reaches the water's temperature: the pinch can't go below zero
    with pytest.warns(kj.UncertaintyWarning, match="poor estimate"):
        str(condenser().solve(UA=Quantity(1.1, "kW/K", uncertainty=0.1)).pinch)


# ------------------------------------------------------------------- tables

def test_the_tables_show_it():
    hx = water_to_water(Quantity(4.2, "kW/K"), Quantity(9.0, "kW/K"))
    lines = hx.table().splitlines()
    assert "C = (4.20 ± 0.06) kW/K" in hx.table() and f"q = {hx.q.to('kW')}" in lines
    assert len({line.index("T") if "T in" in line else len(line) for line in lines[1:4]}) <= 2
    assert str(hx.q.to("kW")) in hx._repr_html_()


def test_curves_have_it_at_each_point():
    design = water_to_water(UA=Quantity(9000, "W/K", uncertainty=900))
    curves = design.off_design("cold", C=exact([3000, 6270, 9000], "W/K"))
    found = _core.spread_of(curves["q"]).size()
    assert found == pytest.approx([size(point.q) for point in curves.points]) and all(found > 0)
    assert str(curves.points[0].q.to("kW").magnitude)[:3] in curves.table() and curves.table().count("±") >= 9
