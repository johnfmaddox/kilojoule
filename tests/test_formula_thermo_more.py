"""
Thermodynamics beyond the balances: ideal-gas processes and cycles traced
state by state, exergy balances, equations of state at their critical
points, moist air and combustion against well-known values.
"""

import math

import pytest
from scipy import optimize

from kilojoule import Quantity, formulas as F


TH = F.thermo
R, k = 0.287, 1.4
c_v, c_p = R/(k - 1), k*R/(k - 1)


def value(formula, unit="", **given):
    """The formula's output as a number; a plain number given for a symbol
    with units is taken to be in them"""
    for name, number in given.items():
        symbol = formula.symbols.get(name)
        if symbol is not None and symbol.units and not hasattr(number, "to") and not isinstance(number, str):
            given[name] = Quantity(number, symbol.units)
    out = formula.evaluate(formula.output, **given)
    return float(out.to(unit).magnitude) if hasattr(out, "to") else float(out)


# ----------------------------------------------------- processes and cycles

def test_isentropic_relations_agree_and_generate_no_entropy():
    T_1, p_1, p_2 = 300.0, 100.0, 800.0
    T_2 = value(TH.isentropic_temperature, "K", T_1=T_1, p_1=p_1, p_2=p_2, gamma=k, given="pressures")
    v_1, v_2 = R*T_1/p_1, R*T_2/p_2
    assert value(TH.isentropic_temperature, "K", T_1=T_1, v_1=v_1, v_2=v_2, gamma=k, given="volumes") == pytest.approx(T_2)
    assert value(TH.isentropic_pressure, "kPa", p_1=p_1, v_1=v_1, v_2=v_2, gamma=k) == pytest.approx(p_2)
    assert value(TH.ideal_gas_entropy_change, "kJ/kg/K", c_p=c_p, R=R, T_1=T_1, T_2=T_2, p_1=p_1, p_2=p_2) == pytest.approx(0, abs=1e-12)
    assert value(TH.ideal_gas_specific_heat, "kJ/kg/K", R=R, gamma=k, of="constant pressure") == pytest.approx(c_p)
    assert c_p - value(TH.ideal_gas_specific_heat, "kJ/kg/K", R=R, gamma=k, of="constant volume") == pytest.approx(R)
    # the isentropic compressor's work is the enthalpy rise; isothermal takes least, isentropic most
    work = lambda process, **more: value(TH.steady_flow_compression_work, "kJ/kg", R=R, T_1=T_1, p_1=p_1, p_2=p_2, process=process, **more)
    assert work("isentropic", gamma=k) == pytest.approx(c_p*(T_2 - T_1))
    assert work("isothermal") < work("polytropic", n=1.2) < work("polytropic", n=1.3) < work("isentropic", gamma=k)
    assert work("polytropic", n=k) == pytest.approx(work("isentropic", gamma=k))
    assert value(TH.nozzle_exit_velocity, "m/s", h_i=1.0, h_e=0.0) == pytest.approx(math.sqrt(2000))


def cycle(r, r_p=1.0, r_c=1.0):
    """The air-standard dual cycle traced state by state: efficiency and net work per kg from 300 K, 100 kPa"""
    T_1 = 300.0
    T_2 = T_1*r**(k - 1)
    T_3 = T_2*r_p                       # constant volume
    T_4 = T_3*r_c                       # constant pressure
    T_5 = T_4*(r_c/r)**(k - 1)          # expansion back to the first volume
    q_in = c_v*(T_3 - T_2) + c_p*(T_4 - T_3)
    q_out = c_v*(T_5 - T_1)
    return 1 - q_out/q_in, q_in - q_out


def test_reciprocating_cycles_traced_state_by_state():
    assert value(TH.otto_efficiency, r=9, gamma=k) == pytest.approx(cycle(9, r_p=2.5)[0])
    assert value(TH.diesel_efficiency, r=18, r_c=2, gamma=k) == pytest.approx(cycle(18, r_c=2)[0])
    assert value(TH.dual_cycle_efficiency, r=16, r_c=1.5, r_p=1.6, gamma=k) == pytest.approx(cycle(16, r_p=1.6, r_c=1.5)[0])
    # the dual cycle contains the other two, and at one compression ratio Otto beats Diesel
    assert value(TH.dual_cycle_efficiency, r=9, r_c=1, r_p=2.5, gamma=k) == pytest.approx(value(TH.otto_efficiency, r=9, gamma=k))
    assert value(TH.dual_cycle_efficiency, r=18, r_c=2, r_p=1, gamma=k) == pytest.approx(value(TH.diesel_efficiency, r=18, r_c=2, gamma=k))
    assert value(TH.diesel_efficiency, r=12, r_c=2, gamma=k) < value(TH.otto_efficiency, r=12, gamma=k)
    assert value(TH.diesel_efficiency, r=12, r_c=1 + 1e-9, gamma=k) == pytest.approx(value(TH.otto_efficiency, r=12, gamma=k), rel=1e-6)
    efficiency, work = cycle(9, r_p=2.5)
    v_1 = R*300/100
    mep = value(TH.mean_effective_pressure, "kPa", w_net=work, v_max=v_1, v_min=v_1/9)
    assert mep*(v_1 - v_1/9) == pytest.approx(work) and 300 < mep < 1000
    assert value(TH.compression_ratio, V_d=5e-4, V_c=6.25e-5) == pytest.approx(9)
    assert value(TH.thermal_efficiency, W_net=work, Q_in=work/efficiency) == pytest.approx(efficiency)


def brayton(r_p, T_1=300.0, T_3=1300.0, regenerated=False):
    x = r_p**((k - 1)/k)
    T_2, T_4 = T_1*x, T_3/x
    w_c, w_t = c_p*(T_2 - T_1), c_p*(T_3 - T_4)
    q_in = c_p*(T_3 - (T_4 if regenerated else T_2))
    return (w_t - w_c)/q_in, w_t - w_c, w_c/w_t


def test_the_brayton_cycle_traced_state_by_state():
    assert value(TH.brayton_efficiency, r_p=10, gamma=k, cycle="simple") == pytest.approx(brayton(10)[0])
    assert value(TH.brayton_efficiency, r_p=10, gamma=k, T_1=300.0, T_3=1300.0, cycle="regenerative") == pytest.approx(brayton(10, regenerated=True)[0])
    best = optimize.minimize_scalar(lambda r: -brayton(r)[1], bounds=(2, 60), method="bounded", options={"xatol": 1e-9})
    r_best = value(TH.brayton_optimum_pressure_ratio, T_1=300.0, T_3=1300.0, gamma=k)
    assert r_best == pytest.approx(best.x, rel=1e-5)
    # there the two outlet temperatures are equal, and a regenerator does nothing
    assert brayton(r_best)[0] == pytest.approx(brayton(r_best, regenerated=True)[0])
    efficiency, net, ratio = brayton(10)
    assert value(TH.back_work_ratio, w_c=c_p*300*(10**(0.4/1.4) - 1), w_t=c_p*1300*(1 - 10**(-0.4/1.4))) == pytest.approx(ratio)
    assert 0.4 < ratio < 0.5
    # a jet: the thrust power over the kinetic energy given to the air
    thrust = value(TH.jet_thrust, "N", mdot=50.0, Vel_e=900.0, Vel_0=250.0)
    assert value(TH.propulsive_efficiency, Vel_e=900.0, Vel_0=250.0) == pytest.approx(thrust*250/(50*(900**2 - 250**2)/2))


def test_coefficients_of_performance():
    cold = value(TH.coefficient_of_performance, Q_L=300.0, W_in=100.0, device="refrigerator")
    warm = value(TH.coefficient_of_performance, Q_L=300.0, W_in=100.0, device="heat pump")
    assert (cold, warm) == pytest.approx((3, 4))
    assert value(TH.carnot_cop_heat_pump, T_L=270.0, T_H=300.0) == pytest.approx(value(TH.carnot_cop_refrigerator, T_L=270.0, T_H=300.0) + 1)


# ------------------------------------------------------------------- exergy

def test_an_exergy_balance_on_an_air_turbine():
    # air expands from 1000 K, 800 kPa to 100 kPa in a turbine of 85% isentropic efficiency; environment 300 K, 100 kPa
    T_0, p_0, T_1, p_1, p_2, eta = 300.0, 100.0, 1000.0, 800.0, 100.0, 0.85
    T_2s = value(TH.isentropic_temperature, "K", T_1=T_1, p_1=p_1, p_2=p_2, gamma=k, given="pressures")
    T_2 = T_1 - eta*(T_1 - T_2s)
    work = c_p*(T_1 - T_2)
    psi = lambda T, p: value(TH.ideal_gas_flow_exergy, "kJ/kg", c_p=c_p, T=T, T_0=T_0, R=R, p=p, p_0=p_0)
    generated = value(TH.ideal_gas_entropy_change, "kJ/kg/K", c_p=c_p, R=R, T_1=T_1, T_2=T_2, p_1=p_1, p_2=p_2)
    destroyed = value(TH.exergy_destruction, "kJ", T_0=T_0, S_gen=generated)
    assert psi(T_1, p_1) - psi(T_2, p_2) == pytest.approx(work + destroyed)
    assert destroyed > 0 and value(TH.second_law_efficiency, X_recovered=work, X_expended=psi(T_1, p_1) - psi(T_2, p_2)) == pytest.approx(
        1 - destroyed/(psi(T_1, p_1) - psi(T_2, p_2)))
    assert psi(T_0, p_0) == pytest.approx(0, abs=1e-12)
    # the general flow exergy with the ideal gas's enthalpy and entropy differences
    general = value(TH.flow_exergy, "kJ/kg", h=c_p*T_1, h_0=c_p*T_0, T_0=T_0, s=c_p*math.log(T_1/T_0) - R*math.log(p_1/p_0), s_0=0.0)
    assert general == pytest.approx(psi(T_1, p_1))
    assert value(TH.flow_exergy, "kJ/kg", h=0.0, h_0=0.0, T_0=T_0, s=0.0, s_0=0.0, Vel=200.0, z=100.0) == pytest.approx(20 + 0.980665)
    # a closed system's exergy differs from the flow exergy by (p - p_0) v
    u, v, u_0, v_0 = c_v*T_1, R*T_1/p_1, c_v*T_0, R*T_0/p_0
    closed = value(TH.closed_system_exergy, "kJ/kg", u=u, u_0=u_0, p_0=p_0, v=v, v_0=v_0, T_0=T_0, s=c_p*math.log(T_1/T_0) - R*math.log(p_1/p_0), s_0=0.0)
    assert psi(T_1, p_1) - closed == pytest.approx((p_1 - p_0)*v)


def test_heat_carries_exergy_and_its_transfer_destroys_some():
    Q, T_H, T_L, T_0 = 1000.0, 600.0, 400.0, 300.0
    lost = value(TH.heat_exergy, "kJ", Q=Q, T_0=T_0, T=T_H) - value(TH.heat_exergy, "kJ", Q=Q, T_0=T_0, T=T_L)
    generated = value(TH.entropy_generation_heat_transfer, "kJ/K", Q=Q, T_H=T_H, T_L=T_L)
    assert lost == pytest.approx(value(TH.exergy_destruction, "kJ", T_0=T_0, S_gen=generated))
    assert value(TH.heat_exergy, "kJ", Q=Q, T_0=T_0, T=T_H) == pytest.approx(Q*value(TH.carnot_efficiency, T_L=T_0, T_H=T_H))


# --------------------------------------------- property relations and EOS

WATER = dict(R=0.4615, T_c=647.1, p_c=22064.0)


@pytest.mark.parametrize("equation, Z_c, extra", [(TH.van_der_waals, 0.375, {}), (TH.redlich_kwong, 1/3, {}), (TH.soave_redlich_kwong, 1/3, {"omega": 0.344}),
                                                  (TH.peng_robinson, 0.3074, {"omega": 0.344})])
def test_a_cubic_equation_has_its_critical_point_where_it_should(equation, Z_c, extra):
    v_c = Z_c*WATER["R"]*WATER["T_c"]/WATER["p_c"]
    p = lambda v, T=WATER["T_c"]: value(equation, "kPa", T=T, v=v, **WATER, **extra)
    assert p(v_c) == pytest.approx(WATER["p_c"], rel=2e-4)
    # a horizontal inflection there: the isotherm is flat to first and second order
    h = 0.01*v_c
    slope = (p(v_c + h) - p(v_c - h))/(2*h)
    curvature = (p(v_c + h) - 2*p(v_c) + p(v_c - h))/h**2
    assert abs(slope)*v_c/WATER["p_c"] < 2e-3 and abs(curvature)*v_c**2/WATER["p_c"] < 2e-2
    # far from the critical point it is an ideal gas
    assert p(100.0, T=1000.0) == pytest.approx(WATER["R"]*1000/100, rel=2e-3)


def test_compressibility_and_the_virial_correlation():
    assert value(TH.compressibility_factor, p=101.325, v=0.287*300/101.325, R=0.287, T=300.0) == pytest.approx(1)
    Z = lambda T_r, p_r, omega=0.0: value(TH.pitzer_virial, T_r=T_r, p_r=p_r, omega=omega)
    assert Z(1.0, 0.2) == pytest.approx(1 + (0.083 - 0.422)*0.2) and Z(5.0, 1e-9) == pytest.approx(1)
    # against Peng and Robinson's equation for a simple fluid at a moderate pressure: within 3%
    T, p_target = 1.2*150.7, 0.5*4863.0                             # argon-like: T_c 150.7 K, p_c 4863 kPa, omega about 0
    gas = dict(R=0.2081, T_c=150.7, p_c=4863.0, omega=0.0)
    v = optimize.brentq(lambda v: value(TH.peng_robinson, "kPa", T=T, v=v, **gas) - p_target, 0.005, 0.1)
    assert value(TH.compressibility_factor, p=p_target, v=v, R=0.2081, T=T) == pytest.approx(Z(1.2, 0.5), rel=0.03)


def test_property_relations_against_steam_and_an_ideal_gas():
    # steam at 100 C: v_fg = 1.6720 m^3/kg, dp/dT = 3.616 kPa/K, h_fg = 2256.4 kJ/kg
    assert value(TH.clapeyron, "kJ/kg", T=373.15, v_fg=1.6720, dp_dT=3.616) == pytest.approx(2256.4, rel=2e-3)
    # the saturation pressure at 120 C is 198.67 kPa; the approximation, with a constant h_fg, is within 2%
    assert value(TH.clausius_clapeyron, "kPa", p_1=101.325, h_fg=2230.0, R=0.4615, T_1=373.15, T_2=393.15) == pytest.approx(198.67, rel=0.02)
    # an ideal gas: beta = 1/T and kappa_T = 1/p, so no Joule-Thomson effect and c_p - c_v = R
    T, p = 300.0, 200.0
    v = 0.287*T/p
    assert value(TH.joule_thomson_coefficient, "K/kPa", v=v, T=T, beta=1/T, c_p=1.005) == pytest.approx(0, abs=1e-15)
    assert value(TH.specific_heat_difference, "kJ/kg/K", v=v, T=T, beta=1/T, kappa_T=1/p) == pytest.approx(0.287)
    assert value(TH.gibbs_phase_rule, C=1, P=3) == 0


# ---------------------------------------------- moist air and combustion

def test_moist_air_relations():
    # air at 25 C and 50% relative humidity at one atmosphere: p_g = 3.1698 kPa
    p_g = 3.1698
    p_v = 0.5*p_g
    omega = value(TH.humidity_ratio, p_v=p_v)
    assert omega == pytest.approx(0.00988, abs=5e-5)
    assert value(TH.relative_humidity, p_v=p_v, p_g=p_g) == pytest.approx(0.5)
    assert value(TH.moist_air_enthalpy, "kJ/kg", T=298.15, omega=omega) == pytest.approx(50.3, abs=0.3)
    assert value(TH.moist_air_specific_volume, "m^3/kg", T=298.15, omega=omega) == pytest.approx(0.858, abs=0.002)
    # the dry air's own ideal gas law at its partial pressure
    assert value(TH.moist_air_specific_volume, "m^3/kg", T=298.15, omega=omega) == pytest.approx(0.287042*298.15/(101.325 - p_v), rel=1e-4)
    # an adiabatic saturator: the energy balance it comes from, per kg of dry air
    c_pa, T_1, T_2, omega_2, h_fg2, h_g1, h_f2 = 1.006, 298.15, 288.15, 0.01065, 2465.4, 2546.5, 62.98
    omega_1 = value(TH.adiabatic_saturation, T_1=T_1, T_2=T_2, omega_2=omega_2, h_fg2=h_fg2, h_g1=h_g1, h_f2=h_f2)
    h_g2 = h_f2 + h_fg2
    assert c_pa*T_1 + omega_1*h_g1 + (omega_2 - omega_1)*h_f2 == pytest.approx(c_pa*T_2 + omega_2*h_g2)
    assert 0 < omega_1 < omega_2
    mixed = value(TH.adiabatic_mixing, "kJ/kg", mdot_1=2.0, x_1=50.0, mdot_2=1.0, x_2=80.0)
    assert 3.0*mixed == pytest.approx(2*50 + 1*80)


def test_a_cooling_tower_by_the_effectiveness_method():
    # water from 40 to 30 C: saturated air's enthalpy is 166.8 and 100.0 kJ/kg at those temperatures
    c_s = (166.8 - 100.0)/10
    counterflow = lambda NTU, C_r: value(F.heat_transfer.counterflow_effectiveness, NTU=NTU, C_r=C_r)
    general = lambda NTU, m: (1 - math.exp(-NTU*(1 - m)))/(1 - m*math.exp(-NTU*(1 - m)))     # the counterflow relation, for any ratio
    NTU = 1.5
    m_star = value(TH.cooling_tower_capacity_ratio, mdot_a=6.0, c_s=c_s, mdot_w=12.0)
    assert m_star == pytest.approx(6*c_s/(12*4.18)) and m_star < 1
    assert counterflow(NTU, m_star) == pytest.approx(general(NTU, m_star))
    # with more air than the water can match, m* above 1: the rule in the formula's instructions
    large = value(TH.cooling_tower_capacity_ratio, mdot_a=10.0, c_s=c_s, mdot_w=12.0)
    assert large > 1 and counterflow(NTU*large, 1/large)/large == pytest.approx(general(NTU, large))
    heat = value(TH.cooling_tower_heat_rate, "kW", epsilon_a=general(NTU, large), mdot_a=10.0, h_sw=166.8, h_a=58.0)
    # the water cannot be cooled below where its saturated air's enthalpy meets the entering air's
    assert 0 < heat < 12*4.18*(166.8 - 58.0)/c_s


def test_combustion_and_a_fuel_cell():
    AF = lambda **fuel: value(TH.stoichiometric_air_fuel_ratio, **fuel)
    assert (AF(x=1, y=4), AF(x=8, y=18), AF(x=2, y=6, z=1)) == pytest.approx((17.2, 15.1, 9.0), abs=0.05)
    assert AF(x=0, y=2) == pytest.approx(34.2, abs=0.2)                                  # hydrogen
    assert value(TH.equivalence_ratio, AF_st=17.2, AF=1.2*17.2) == pytest.approx(1/1.2)
    # methane: HHV 55 500 kJ/kg, LHV 50 050 kJ/kg; a quarter of its mass is hydrogen
    assert value(TH.lower_heating_value, "kJ/kg", HHV=55500.0, w_H=4*1.008/16.043) == pytest.approx(50050, rel=2e-3)
    assert value(TH.reversible_cell_voltage, "V", Delta_G=-237140.0, n_e=2) == pytest.approx(1.229, abs=5e-4)
