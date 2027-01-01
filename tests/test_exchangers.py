"""
kj.exchangers: the flow arrangements' relations against the formula
library's closed forms and against their limits; an exchanger sized and
rated each way round; streams whose properties are looked up, through a
change of phase; the library's regenerator and its wall that conducts along
its length against the cases with known answers.
"""

import math

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, exchangers, formulas as F
from kilojoule.exchangers import HeatExchanger
from kilojoule.formulas import _exchangers

HT = F.heat_transfer

CASES = [(0.4, 0.3), (1.5, 0.7), (2.5, 1.0), (1.0, 2.0), (3.0, 4.0), (0.8, 1.6)]


def value(formula, **given):
    out = formula.evaluate(formula.output, **given)
    return float(out.to("").magnitude) if hasattr(out, "to") else float(out)


# ------------------------------------------------------- the arrangements

@pytest.mark.parametrize("NTU, R", CASES)
@pytest.mark.parametrize("shell, passes, formula, option", [
    ("E", 3, "three_tube_pass_shell_effectiveness", None),
    ("E", 4, "four_tube_pass_shell_effectiveness", None),
    ("J", 1, "divided_flow_shell_effectiveness", "one"),
    ("J", 2, "divided_flow_shell_effectiveness", "two"),
    ("J", 4, "divided_flow_shell_effectiveness", "four"),
    ("G", 1, "split_flow_shell_effectiveness", "one"),
    ("G", 2, "split_flow_shell_effectiveness", "two"),
    ("H", 1, "double_split_flow_shell_effectiveness", "one"),
    ("H", 2, "double_split_flow_shell_effectiveness", "two"),
])
def test_a_shells_closed_form_is_the_solution_of_its_energy_balances(shell, passes, formula, option, NTU, R):
    """The library's closed forms, special cases of R included, against the
    streams' balances solved exactly"""
    given = dict(NTU_s=NTU, R_s=R) | ({} if option is None else {"tube_passes": option})
    solved = exchangers.arrangement_effectiveness("shell and tube", NTU, R, shell=shell, tube_passes=passes)
    assert value(getattr(HT, formula), **given) == pytest.approx(solved, rel=1e-9)


@pytest.mark.parametrize("NTU, R", CASES)
def test_two_tube_passes_and_the_simple_arrangements(NTU, R):
    P = exchangers.arrangement_effectiveness
    C_r = min(R, 1/R)
    NTU_min = NTU*max(R, 1)          # on the smaller heat capacity rate
    as_effectiveness = lambda P_1: P_1*max(R, 1)       # noqa: E731
    two = as_effectiveness(P("shell and tube", NTU, R, tube_passes=2))
    assert two == pytest.approx(value(HT.shell_and_tube_effectiveness, NTU_1=NTU_min, C_r=C_r), rel=1e-9)
    assert as_effectiveness(P("counterflow", NTU, R)) == pytest.approx(
        value(HT.counterflow_effectiveness, NTU=NTU_min, C_r=C_r), rel=1e-9)
    assert as_effectiveness(P("parallel flow", NTU, R)) == pytest.approx(
        value(HT.parallel_flow_effectiveness, NTU=NTU_min, C_r=C_r), rel=1e-9)
    assert as_effectiveness(P("cross flow", NTU, R, mixed="both")) == pytest.approx(
        value(HT.cross_flow_both_mixed_effectiveness, NTU=NTU_min, C_r=C_r), rel=1e-9)
    assert as_effectiveness(P("cross flow", NTU, R)) == pytest.approx(
        value(HT.cross_flow_unmixed_series_effectiveness, NTU=NTU_min, C_r=C_r), rel=1e-9)
    # one fluid mixed: the library's two forms say which heat capacity rate is the mixed one
    mixed_is_min = HT.cross_flow_cmin_mixed_effectiveness if R <= 1 else HT.cross_flow_cmax_mixed_effectiveness
    mixed_is_max = HT.cross_flow_cmax_mixed_effectiveness if R <= 1 else HT.cross_flow_cmin_mixed_effectiveness
    assert as_effectiveness(P("cross flow", NTU, R, mixed="fluid 1")) == pytest.approx(
        value(mixed_is_min, NTU=NTU_min, C_r=C_r), rel=1e-9)
    assert as_effectiveness(P("cross flow", NTU, R, mixed="fluid 2")) == pytest.approx(
        value(mixed_is_max, NTU=NTU_min, C_r=C_r), rel=1e-9)


def test_cross_flow_unmixed_against_a_grid_of_small_exchangers():
    """The series against the two balances marched cell by cell"""
    def grid(NTU, C_r, m=240):
        T_2 = np.zeros(m)
        ua, c_1, c_2 = NTU/m/m, 1/m, 1/C_r/m
        out = 0.0
        for _ in range(m):
            t = 1.0
            for j in range(m):
                q = ua*(t - T_2[j])/(1 + ua/(2*c_1) + ua/(2*c_2))
                t -= q/c_1
                T_2[j] += q/c_2
            out += t/m
        return 1 - out
    for NTU, C_r in ((1.0, 0.5), (2.0, 1.0), (4.0, 0.25)):
        assert value(HT.cross_flow_unmixed_series_effectiveness, NTU=NTU, C_r=C_r) == pytest.approx(grid(NTU, C_r), abs=2e-5)
    # the one-line approximation is within 2% of it from NTU = 1 up, and up to 4% low below that
    for NTU in (1, 2, 4, 7, 10):
        for C_r in (0.25, 0.5, 1.0):
            exact = value(HT.cross_flow_unmixed_series_effectiveness, NTU=NTU, C_r=C_r)
            assert value(HT.cross_flow_unmixed_effectiveness, NTU=NTU, C_r=C_r) == pytest.approx(exact, rel=0.02)
    low = value(HT.cross_flow_unmixed_effectiveness, NTU=0.25, C_r=1)/value(HT.cross_flow_unmixed_series_effectiveness, NTU=0.25, C_r=1)
    assert 0.96 < low < 0.97
    assert value(HT.cross_flow_unmixed_series_effectiveness, NTU=2, C_r=0) == pytest.approx(1 - math.exp(-2))
    # solved for NTU, which has a root finder ask for sizes of any magnitude: bounded work each time
    NTU = HT.cross_flow_unmixed_series_effectiveness.evaluate("NTU", epsilon=0.6, C_r=0.8)
    assert value(HT.cross_flow_unmixed_series_effectiveness, NTU=float(NTU), C_r=0.8) == pytest.approx(0.6, rel=1e-6)
    assert _exchangers.cross_flow_unmixed(1e12, 0.5) == pytest.approx(1, abs=1e-6)
    assert _exchangers.cross_flow_unmixed(1e9, 1.0) == pytest.approx(1 - 1/math.sqrt(math.pi*1e9), abs=1e-7)
    # the counted-and-integrated form meets the term-by-term sum where one takes over from the other
    below, above = _exchangers.cross_flow_unmixed(18400, 1.0), _exchangers.cross_flow_unmixed(18500, 1.0)
    assert above > below and above - below < 2e-5
    assert _exchangers.cross_flow_unmixed(18500, 1.0) == pytest.approx(1 - 1/math.sqrt(math.pi*18500), abs=2e-5)
    assert value(HT.cross_flow_unmixed_series_effectiveness, NTU=500, C_r=1) == pytest.approx(1, abs=0.03)


def test_limits_of_the_shells():
    P = exchangers.arrangement_effectiveness
    for shell, passes in (("E", 1), ("E", 2), ("E", 5), ("J", 3), ("G", 1), ("H", 2)):
        # a tube fluid of endless capacity, a small exchanger, and energy conserved
        assert P("shell and tube", 1.3, 0, shell=shell, tube_passes=passes) == pytest.approx(1 - math.exp(-1.3))
        assert P("shell and tube", 1e-3, 0.7, shell=shell, tube_passes=passes) == pytest.approx(1e-3, rel=2e-3)
        # no arrangement does better than counterflow, which one tube pass against the shell fluid is
        assert P("shell and tube", 2.0, 0.7, shell=shell, tube_passes=passes) <= P("counterflow", 2.0, 0.7) + 1e-12
    # one tube pass against the shell fluid is counterflow
    assert P("shell and tube", 2.0, 0.7, shell="E", tube_passes=1) == pytest.approx(P("counterflow", 2.0, 0.7))
    # an even number of passes is nearly the two-pass shell
    assert P("shell and tube", 2.0, 0.7, tube_passes=6) == pytest.approx(P("shell and tube", 2.0, 0.7), rel=0.01)
    with pytest.raises(ValueError, match="one or two tube passes"):
        P("shell and tube", 1, 1, shell="G", tube_passes=4)
    # a very large exchanger is at the effectiveness it tends to, and still solved
    for shell, passes, R in (("E", 2, 0.7), ("J", 2, 1.0), ("G", 2, 3.0), ("H", 1, 0.2)):
        large = P("shell and tube", 600, R, shell=shell, tube_passes=passes)
        assert large == pytest.approx(P("shell and tube", 3000, R, shell=shell, tube_passes=passes), abs=1e-9)
        assert large == pytest.approx(P("shell and tube", 150, R, shell=shell, tube_passes=passes), abs=1e-4)
        assert 0 < large < 1 and large*R < 1 + 1e-9
    limit = 2/(1 + 0.7 + math.sqrt(1 + 0.7**2))
    assert P("shell and tube", 5000, 0.7) == pytest.approx(limit, abs=1e-9)
    with pytest.raises(ValueError, match="no flow arrangement"):
        P("spiral", 1, 1)


def test_shells_in_series_and_the_library_formulas_that_combine_them():
    P = exchangers.arrangement_effectiveness
    one = P("shell and tube", 0.9, 0.6)
    three = P("shell and tube", 2.7, 0.6, shells=3)
    pair = value(HT.series_exchangers_effectiveness, P_A=one, P_B=one, R_1=0.6, coupling="counterflow")
    assert value(HT.series_exchangers_effectiveness, P_A=pair, P_B=one, R_1=0.6, coupling="counterflow") == pytest.approx(three)
    # the library's multiple-shell relation, written with the effectiveness
    assert value(HT.multiple_shell_pass_effectiveness, epsilon_1=one, C_r=0.6, n=3) == pytest.approx(three)
    # two in overall parallel flow: both fluids through a parallel-flow unit, then a counterflow one
    a, b = P("parallel flow", 0.8, 0.6), P("counterflow", 1.1, 0.6)
    assert value(HT.series_exchangers_effectiveness, P_A=a, P_B=b, R_1=0.6, coupling="parallel flow") == pytest.approx(
        (1 - (1 - 1.6*a)*(1 - 1.6*b))/1.6)


def test_inverse_and_correction_factor():
    for name, options in (("counterflow", {}), ("parallel flow", {}), ("cross flow", {}),
                          ("cross flow", {"mixed": "fluid 1"}), ("shell and tube", {"shell": "J", "tube_passes": 2}),
                          ("shell and tube", {"shells": 2})):
        P = exchangers.arrangement_effectiveness(name, 1.4, 0.8, **options)
        assert exchangers.transfer_units(name, P, 0.8, **options) == pytest.approx(1.4, rel=1e-8)
    assert exchangers.correction_factor("counterflow", 0.6, 0.8) == pytest.approx(1)
    # one shell pass, two tube passes: the classical closed form, with P and R of the tube fluid
    P_shell = exchangers.arrangement_effectiveness("shell and tube", 1.2, 0.8)
    classical = value(HT.lmtd_correction_factor, P=P_shell*0.8, R=1/0.8)
    assert exchangers.correction_factor("shell and tube", P_shell, 0.8) == pytest.approx(classical, rel=1e-8)
    assert value(HT.lmtd_correction_from_ntu, P_1=P_shell, R_1=0.8, NTU_1=1.2) == pytest.approx(classical, rel=1e-8)
    # past what an arrangement can reach
    with pytest.raises(ValueError, match="can't reach"):
        exchangers.transfer_units("parallel flow", 0.6, 1.0)
    with pytest.raises(ValueError, match="past the other's inlet"):
        exchangers.transfer_units("counterflow", 0.9, 1.5)


# --------------------------------------------------------- the exchanger

def shell_and_tube():
    hx = HeatExchanger("shell and tube", tube_passes=2)
    hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
    hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
    return hx


def test_rating_and_sizing_agree():
    hx = shell_and_tube().solve(UA=Quantity(9, "kW/K"))
    C_min, C_max = 4200.0, 1.5*4180
    assert hx.C_r == pytest.approx(C_min/C_max) and hx.NTU == pytest.approx(9000/C_min)
    epsilon = value(HT.shell_and_tube_effectiveness, NTU_1=hx.NTU, C_r=hx.C_r)
    assert hx.effectiveness == pytest.approx(epsilon, rel=1e-9)
    assert hx.q.to("W").magnitude == pytest.approx(epsilon*C_min*130)
    assert hx.hot.T_out.to("K").magnitude == pytest.approx(423.15 - hx.q.magnitude/C_min)
    assert hx.cold.T_out.to("K").magnitude == pytest.approx(293.15 + hx.q.magnitude/C_max)
    assert hx.q_max.magnitude == pytest.approx(C_min*130)
    # F times the counterflow log mean difference times UA is the heat rate
    d_1, d_2 = (hx.hot.T_in - hx.cold.T_out).magnitude, (hx.hot.T_out - hx.cold.T_in).magnitude
    lmtd = (d_1 - d_2)/math.log(d_1/d_2)
    assert hx.F*lmtd*9000 == pytest.approx(hx.q.magnitude, rel=1e-9)
    assert hx.mean_temperature_difference.magnitude == pytest.approx(float(hx.F)*lmtd, rel=1e-9)
    q = hx.q
    # the same exchanger from its heat rate, its effectiveness, and an outlet
    assert shell_and_tube().solve(q=q).UA.magnitude == pytest.approx(9000, rel=1e-8)
    assert shell_and_tube().solve(effectiveness=epsilon).UA.magnitude == pytest.approx(9000, rel=1e-8)
    again = HeatExchanger("shell and tube", tube_passes=2)
    again.hot(C=Quantity(4200, "W/K"), T_in=Quantity(423.15, "K"), T_out=hx.hot.T_out)
    again.cold(C=Quantity(C_max, "W/K"), T_in=Quantity(293.15, "K"))
    assert again.solve().UA.magnitude == pytest.approx(9000, rel=1e-8)
    # with a coefficient, the area
    sized = shell_and_tube().solve(A=Quantity(18, "m^2"), U=Quantity(500, "W/m^2/K"))
    assert sized.q.magnitude == pytest.approx(q.magnitude) and sized.A.magnitude == pytest.approx(18)
    assert "two" not in hx.table() and "2 tube passes" in hx.table() and "<table>" in hx._repr_html_()


def test_which_fluid_is_in_the_shell_and_which_is_mixed():
    def solved(**options):
        hx = HeatExchanger(**options)
        hx.hot(C=Quantity(1000, "W/K"), T_in=Quantity(400, "K"))
        hx.cold(C=Quantity(2500, "W/K"), T_in=Quantity(300, "K"))
        return hx.solve(UA=Quantity(1800, "W/K")).effectiveness
    P = exchangers.arrangement_effectiveness
    # divided flow isn't the same with the fluids exchanged
    hot_in_shell = solved(arrangement="shell and tube", shell="J", tube_passes=1, shell_fluid="hot")
    cold_in_shell = solved(arrangement="shell and tube", shell="J", tube_passes=1, shell_fluid="cold")
    assert hot_in_shell == pytest.approx(P("shell and tube", 1.8, 0.4, shell="J", tube_passes=1))
    assert cold_in_shell == pytest.approx(2.5*P("shell and tube", 1800/2500, 2.5, shell="J", tube_passes=1))
    assert abs(hot_in_shell - cold_in_shell) > 1e-3
    assert solved(arrangement="cross flow", mixed="hot") == pytest.approx(
        value(HT.cross_flow_cmin_mixed_effectiveness, NTU=1.8, C_r=0.4))
    assert solved(arrangement="cross flow", mixed="cold") == pytest.approx(
        value(HT.cross_flow_cmax_mixed_effectiveness, NTU=1.8, C_r=0.4))
    assert solved(arrangement="cross flow") == pytest.approx(value(HT.cross_flow_unmixed_series_effectiveness, NTU=1.8, C_r=0.4))


def test_a_stream_at_one_temperature():
    for arrangement in ("counterflow", "parallel flow", "cross flow", "shell and tube"):
        hx = HeatExchanger(arrangement)
        hx.hot(T=Quantity(100, "degC"))           # condensing
        hx.cold(C=Quantity(2000, "W/K"), T_in=Quantity(20, "degC"))
        hx.solve(UA=Quantity(3000, "W/K"))
        assert hx.effectiveness == pytest.approx(1 - math.exp(-1.5), rel=1e-6), arrangement
        assert hx.hot.T_out.magnitude == pytest.approx(373.15) and hx.C_r == 0
    with pytest.raises(ValueError, match="both streams stay at one temperature"):
        both = HeatExchanger()
        both.hot(T=Quantity(400, "K"))
        both.cold(T=Quantity(300, "K"))
        both.solve(UA=Quantity(10, "W/K"))


def test_counterflow_and_parallel_flow_follow_the_temperatures():
    def build(arrangement):
        hx = HeatExchanger(arrangement)
        hx.hot(C=Quantity(1000, "W/K"), T_in=Quantity(400, "K"))
        hx.cold(C=Quantity(1600, "W/K"), T_in=Quantity(300, "K"))
        return hx
    counter = build("counterflow").solve(UA=Quantity(2200, "W/K"))
    assert counter.effectiveness == pytest.approx(value(HT.counterflow_effectiveness, NTU=2.2, C_r=0.625), rel=1e-9)
    assert counter.F == pytest.approx(1, abs=1e-9)
    profile = counter.profile
    assert profile["T_hot"].magnitude[0] == 400 and profile["T_cold"].magnitude[-1] == 300
    # the smaller stream's temperatures close up toward its outlet end
    assert counter.pinch.magnitude == pytest.approx((counter.hot.T_out - counter.cold.T_in).magnitude)
    assert counter.pinch_location == 1
    parallel = build("parallel flow").solve(UA=Quantity(2200, "W/K"))
    assert parallel.effectiveness == pytest.approx(value(HT.parallel_flow_effectiveness, NTU=2.2, C_r=0.625)/1, rel=1e-9)
    assert parallel.F < 1 and parallel.q_max.magnitude == pytest.approx(1000*100)
    assert parallel.pinch.magnitude == pytest.approx((parallel.hot.T_out - parallel.cold.T_out).magnitude)
    # sized from the closest approach
    tight = build("counterflow").solve(pinch=Quantity(5, "delta_degC"))
    assert tight.pinch.magnitude == pytest.approx(5) and tight.hot.T_out.magnitude == pytest.approx(305)
    with pytest.raises(ValueError, match="more than the most possible"):
        build("counterflow").solve(q=Quantity(1.2e5, "W"))
    with pytest.raises(ValueError, match="pinch is for counterflow"):
        other = HeatExchanger("cross flow")
        other.hot(C=Quantity(1000, "W/K"), T_in=Quantity(400, "K"))
        other.cold(C=Quantity(1600, "W/K"), T_in=Quantity(300, "K"))
        other.solve(pinch=Quantity(5, "delta_degC"))
    assert len(counter.zones) == 1 and counter.zones[0]["UA"].magnitude == pytest.approx(2200)
    import matplotlib
    matplotlib.use("Agg")
    from kilojoule import figures
    ax = counter.plot()
    hot, cold = ax.get_lines()
    assert hot.get_color() == figures.ROLE["heat"] and cold.get_color() == figures.ROLE["flow"]
    assert ax.get_ylabel() == "Temperature (°C)"
    assert list(hot.get_ydata()[[0, -1]]) == pytest.approx([126.85, counter.hot.T_out.to("degC").magnitude])
    kelvin = counter.plot(y_units="K")
    assert kelvin.get_ylabel() == "Temperature (K)"
    assert list(kelvin.get_lines()[0].get_ydata()[[0, -1]]) == pytest.approx([400, counter.hot.T_out.magnitude])


def test_what_must_be_given():
    hx = HeatExchanger()
    with pytest.raises(TypeError, match=r"what the hot stream and the cold stream are first: hot\(...\), cold\(...\)"):
        hx.solve(UA=Quantity(1, "W/K"))
    hx.hot(C=Quantity(1000, "W/K"), T_in=Quantity(400, "K"))
    with pytest.raises(TypeError, match=r"what the cold stream is first: cold"):
        hx.solve(UA=Quantity(1, "W/K"))
    hx.cold(C=Quantity(1000, "W/K"), T_in=Quantity(300, "K"))
    with pytest.raises(TypeError, match="give one of"):
        hx.solve()
    with pytest.raises(TypeError, match="give one of"):
        hx.solve(UA=Quantity(1, "W/K"), q=Quantity(2, "W"))
    with pytest.raises(TypeError, match="needs the overall coefficient U"):
        hx.solve(A=Quantity(1, "m^2"))
    with pytest.raises(TypeError, match="give one of"):
        hx.solve(U=Quantity(1, "W/m^2/K"))
    with pytest.raises(RuntimeError, match="solve the exchanger first"):
        hx.q
    with pytest.raises(TypeError, match="or m_dot and c_p"):
        hx.cold(T_in=Quantity(300, "K"))
    with pytest.raises(ValueError, match="no warmer"):
        hx.cold(C=Quantity(1000, "W/K"), T_in=Quantity(450, "K"))
        hx.solve(UA=Quantity(1, "W/K"))


# ----------------------------------------- properties looked up on the way

def test_water_to_water_with_looked_up_properties():
    water = kj.realfluid.Properties("Water")
    hx = HeatExchanger("counterflow")
    hx.hot(fluid=water, m_dot=Quantity(0.5, "kg/s"), p=Quantity(2, "bar"), T_in=Quantity(90, "degC"))
    hx.cold(fluid=water, m_dot=Quantity(0.8, "kg/s"), p=Quantity(2, "bar"), T_in=Quantity(15, "degC"))
    hx.solve(UA=Quantity(4, "kW/K"))
    # energy is conserved, and it is close to constant specific heats at the mean temperatures
    gained = 0.8*(hx.cold.h_out - hx.cold.h_in).to("J/kg").magnitude
    lost = 0.5*(hx.hot.h_in - hx.hot.h_out).to("J/kg").magnitude
    assert gained == pytest.approx(hx.q.magnitude, rel=1e-9) and lost == pytest.approx(hx.q.magnitude, rel=1e-9)
    simple = HeatExchanger("counterflow")
    simple.hot(C=Quantity(0.5*4190, "W/K"), T_in=Quantity(90, "degC"))
    simple.cold(C=Quantity(0.8*4182, "W/K"), T_in=Quantity(15, "degC"))
    simple.solve(UA=Quantity(4000, "W/K"))
    assert hx.q.magnitude == pytest.approx(simple.q.magnitude, rel=5e-3)
    assert hx.hot.x_out is None and hx.effectiveness == pytest.approx(float(simple.effectiveness), rel=5e-3)
    with pytest.raises(AttributeError, match="heat capacity rates that stay the same"):
        hx.NTU
    with pytest.raises(ValueError, match="needs counterflow or parallel flow"):
        other = HeatExchanger("cross flow")
        other.hot(fluid=water, m_dot=Quantity(0.5, "kg/s"), p=Quantity(2e5, "Pa"), T_in=Quantity(360, "K"))
        other.cold(C=Quantity(1000, "W/K"), T_in=Quantity(300, "K"))
        other.solve(UA=Quantity(10, "W/K"))


def test_a_condenser_in_three_zones():
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")

    def condenser():
        hx = HeatExchanger("counterflow")
        hx.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
        hx.cold(fluid=water, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
        return hx
    hx = condenser()
    hx.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"),
              T_out=Quantity(30, "degC"))
    hx.solve()
    zones = hx.zones
    assert [zone["hot"] for zone in zones] == ["vapor", "two-phase", "liquid"]
    assert sum(zone["q"].magnitude for zone in zones) == pytest.approx(hx.q.magnitude)
    assert sum(zone["UA"].magnitude for zone in zones) == pytest.approx(hx.UA.magnitude)
    # the condensing zone's heat rate is the latent heat
    h_fg = (r134a.h(p=Quantity(1, "MPa"), x=1) - r134a.h(p=Quantity(1, "MPa"), x=0)).to("J/kg").magnitude
    assert zones[1]["q"].magnitude == pytest.approx(0.05*h_fg, rel=1e-6)
    # each zone is a counterflow exchanger between its own end temperatures
    profile = hx.profile
    T_sat = r134a.T(p=Quantity(1, "MPa"), x=0.5).to("K").magnitude
    inside = profile["T_hot"].magnitude[np.isclose(profile["T_hot"].magnitude, T_sat, atol=1e-6)]
    assert len(inside) > 50
    assert hx.pinch.magnitude > 0 and 0 < hx.pinch_location <= 1
    # the same exchanger found from its conductance, and the area from a coefficient in each zone
    again = condenser().solve(UA=hx.UA)
    assert again.q.magnitude == pytest.approx(hx.q.magnitude, rel=1e-6)
    assert again.hot.T_out.to("degC").magnitude == pytest.approx(30, abs=1e-3)
    U = {"vapor": 400.0, "two-phase": 1500.0, "liquid": 700.0}
    area = sum(zone["UA"].magnitude/U[zone["hot"]] for zone in zones)
    rated = condenser().solve(A=Quantity(area, "m^2"), U=lambda hot, cold: Quantity(U[hot], "W/m^2/K"))
    assert rated.q.magnitude == pytest.approx(hx.q.magnitude, rel=1e-6)
    assert rated.A.magnitude == pytest.approx(area) and [zone["U"].magnitude for zone in rated.zones] == [400, 1500, 700]
    # stopped part-way through condensing
    partly = condenser()
    partly.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1e6, "Pa"), T_in=Quantity(70, "degC"), x_out=0.4)
    partly.solve()
    assert partly.hot.x_out == pytest.approx(0.4) and partly.hot.T_out.magnitude == pytest.approx(T_sat, abs=1e-6)
    # the most it can do: the water can't be brought to the refrigerant's inlet
    assert 0 < hx.effectiveness < 1 and hx.q_max.magnitude > hx.q.magnitude


def test_an_ideal_gas_stream():
    air = kj.idealgas.Properties("Air")
    hx = HeatExchanger("counterflow")
    hx.hot(fluid=air, m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(600, "K"))
    hx.cold(fluid=air, m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(300, "K"))
    hx.solve(effectiveness=0.8)
    # equal flows of one gas: the hot stream gives up what the cold one gains
    assert (hx.hot.h_in - hx.hot.h_out).magnitude == pytest.approx((hx.cold.h_out - hx.cold.h_in).magnitude)
    assert 530 < hx.cold.T_out.magnitude < 545


# -------------------------------------------- regenerators, a conducting wall

def test_regenerator():
    counter = lambda NTU, C: exchangers.arrangement_effectiveness("counterflow", NTU, C)       # noqa: E731
    wheel = lambda NTU, C_r, **more: value(HT.periodic_regenerator_effectiveness, NTU_o=NTU, C_r=C_r, **more)    # noqa: E731
    # a matrix of endless capacity is a counterflow exchanger
    assert wheel(3, 1e4) == pytest.approx(counter(3, 1), abs=2e-3)
    assert wheel(3, 1e4, C_ratio=0.7) == pytest.approx(counter(3, 0.7), abs=2e-3)
    # a matrix that turns slowly carries little
    assert wheel(3, 0.2) == pytest.approx(0.2, rel=0.02)
    # the library's fit to such solutions
    for NTU, C_r, C_ratio in ((2, 1.5, 1.0), (5, 2, 1.0), (4, 3, 0.8), (8, 5, 0.9)):
        fit = value(HT.regenerator_effectiveness, epsilon_cf=counter(NTU, C_ratio), C_r=C_r)
        assert wheel(NTU, C_r, C_ratio=C_ratio) == pytest.approx(fit, rel=0.02)
    # finer cells change little
    coarse = _exchangers._regenerator_cells(6, 1.2, 1, 1, 120)
    assert _exchangers._regenerator_cells(6, 1.2, 1, 1, 240) == pytest.approx(coarse, abs=1e-3)
    # which side has the better coefficient matters little when the streams are balanced
    assert wheel(4, 2, hA_ratio=3) == pytest.approx(wheel(4, 2, hA_ratio=1/3), abs=1e-9)


def test_a_wall_that_conducts_along_the_exchanger():
    counter = lambda NTU, C: exchangers.arrangement_effectiveness("counterflow", NTU, C)       # noqa: E731
    axial = lambda NTU, C_r, lam: value(HT.conducting_wall_effectiveness, NTU=NTU, C_r=C_r, lambda_w=lam)       # noqa: E731
    assert axial(5, 1, 0) == pytest.approx(counter(5, 1), abs=1e-4)
    assert axial(5, 0.6, 0) == pytest.approx(counter(5, 0.6), abs=1e-4)
    # more conduction, less effect; a wall at one temperature halves a large balanced exchanger
    assert axial(20, 1, 0.01) > axial(20, 1, 0.05) > axial(20, 1, 0.5)
    assert _exchangers._wall_cells(200, 1, 1e4, 1, 200) == pytest.approx(0.5, abs=5e-3)
    # a small conduction parameter costs about that much in a large balanced exchanger
    loss = counter(50, 1) - _exchangers._wall_cells(50, 1, 0.01, 1, 800)
    assert loss == pytest.approx(0.01, rel=0.35)


# ----------------------------------------------------------- cooling tower

def tower():
    found = exchangers.CoolingTower()
    found.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
    found.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
    return found


def test_a_cooling_tower_by_merkels_method():
    air = kj.humidair.Properties()
    cooled = tower().solve(NTU=1.5)
    T_out = cooled.water.T_out.to("K").magnitude
    assert 297.15 < T_out < 313.15 and cooled.NTU == pytest.approx(1.5, rel=1e-6)
    assert cooled.range.magnitude + cooled.approach.magnitude == pytest.approx(16)
    assert cooled.q.magnitude == pytest.approx(10*4186*(313.15 - T_out))
    # the air's enthalpy rises by what the water loses
    h_in = air.specific_enthalpy(temperature=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC")).to("J/kg").magnitude
    assert 9*(cooled.air.h_out.magnitude - h_in) == pytest.approx(cooled.q.magnitude)
    # the integral it is defined by, taken another way
    from scipy import integrate
    h_s = lambda T: float(air.specific_enthalpy(temperature=Quantity(T, "K"), relative_humidity=1.0).to("J/kg").magnitude)   # noqa: E731
    merkel = integrate.quad(lambda T: 4186/(h_s(T) - h_in - 10*4186*(T - T_out)/9), T_out, 313.15)[0]
    assert merkel == pytest.approx(1.5, rel=2e-3)
    # the same tower from the outlet it gives, and from its approach
    assert tower().solve(T_out=cooled.water.T_out).NTU == pytest.approx(1.5, rel=1e-6)
    assert tower().solve(approach=cooled.approach).NTU == pytest.approx(1.5, rel=1e-6)
    # a larger tower cools further, toward the wet-bulb temperature and no farther
    sizes = [tower().solve(NTU=n).approach.magnitude for n in (0.5, 1.5, 4, 50)]
    assert sizes == sorted(sizes, reverse=True) and 0 < sizes[-1] < 0.5
    assert tower().solve(NTU=50).effectiveness == pytest.approx(1, abs=0.01)
    # close to the effectiveness method, which takes saturated air's enthalpy as linear in temperature
    h_sw, h_so = h_s(313.15), h_s(T_out)
    m_star = 9*(h_sw - h_so)/(313.15 - T_out)/(10*4186)
    epsilon = exchangers.arrangement_effectiveness("counterflow", 1.5*10/9, m_star)
    assert epsilon*9*(h_sw - h_in) == pytest.approx(cooled.q.magnitude, rel=0.05)
    # the leaving air is taken as saturated, and carries off the water that evaporated
    assert 0.1 < cooled.evaporation.magnitude < 0.25 and 303 < cooled.air.T_out.magnitude < 313.15
    assert "approach" in cooled.table()


def test_a_cooling_tower_short_of_air():
    """With little air, the air is saturated at the water's temperature before the water is cooled to the wet bulb"""
    starved = exchangers.CoolingTower()
    starved.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
    starved.air(m_dot=Quantity(3, "kg/s"), T_in=Quantity(30, "degC"), relative_humidity=0.6)
    starved.solve(NTU=200)
    assert starved.approach.magnitude > 3 and starved.effectiveness == pytest.approx(1, abs=0.02)
    with pytest.raises(ValueError, match="the coldest this air flow can bring it"):
        starved.solve(approach=Quantity(0.5, "delta_degC"))
    with pytest.raises(TypeError, match="one of NTU, T_out and approach"):
        starved.solve()
    with pytest.raises(TypeError, match="relative humidity, its wet-bulb temperature or its humidity ratio"):
        starved.air(m_dot=Quantity(3, "kg/s"), T_in=Quantity(300, "K"))
    with pytest.raises(ValueError, match="can't cool it"):
        cold = exchangers.CoolingTower()
        cold.water(m_dot=Quantity(1, "kg/s"), T_in=Quantity(15, "degC"))
        cold.air(m_dot=Quantity(1, "kg/s"), T_in=Quantity(30, "degC"), relative_humidity=0.9)
        cold.solve(NTU=1)


# ------------------------------------------------------------ cooling coil

def test_a_dry_cooling_coil_is_a_counterflow_exchanger():
    air = kj.humidair.Properties()
    coil = exchangers.CoolingCoil()
    coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(300.15, "K"), relative_humidity=0.05)          # too dry to condense
    coil.coolant(C=Quantity(6285, "W/K"), T_in=Quantity(279.15, "K"))
    coil.solve(hA_air=Quantity(8000, "W/K"), hA_coolant=Quantity(12000, "W/K"))
    omega = float(air.humidity_ratio(temperature=Quantity(300.15, "K"), relative_humidity=0.05).magnitude)
    h = lambda T: air.specific_enthalpy(temperature=Quantity(T, "K"), humidity_ratio=omega).to("J/kg").magnitude    # noqa: E731
    C_air = 2*float(h(300.65) - h(299.65))
    P = exchangers.arrangement_effectiveness("counterflow", 1/(1/8000 + 1/12000)/C_air, C_air/6285)
    assert coil.q.magnitude == pytest.approx(P*C_air*21, rel=1e-4)
    assert coil.wet_fraction == 0 and coil.condensate.magnitude == 0 and coil.q_latent.magnitude == pytest.approx(0, abs=1e-6)
    assert coil.air.humidity_ratio_out.magnitude == pytest.approx(omega) and coil.coolant.T_out.magnitude == pytest.approx(279.15 + coil.q.magnitude/6285)


def test_a_coil_whose_air_leaves_past_saturation_is_solved():
    # with damper air the march along the coil ends a little past the saturation curve
    coil = exchangers.CoolingCoil()
    coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.7)
    coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
    coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
    assert coil.air.relative_humidity_out == 1
    air = kj.humidair.Properties()
    omega_in = float(air.humidity_ratio(temperature=Quantity(27, "degC"), relative_humidity=0.7).magnitude)
    saturated = float(air.humidity_ratio(temperature=coil.air.T_out, relative_humidity=1.0).magnitude)
    omega_out = coil.air.humidity_ratio_out.to("kg/kg").magnitude
    assert saturated < omega_out < 1.01*saturated
    assert coil.condensate.magnitude == pytest.approx(2*(omega_in - omega_out), rel=1e-6)
    assert coil.q.magnitude == pytest.approx(6285*(coil.coolant.T_out.magnitude - 279.15), rel=1e-6)


def test_a_wet_cooling_coil_conserves_energy_and_water():
    air = kj.humidair.Properties()
    coil = exchangers.CoolingCoil()
    coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
    coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
    coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
    # what the air loses, by the humid air's own enthalpies, less what the condensate carries off, is what the coolant gains
    h_in = air.specific_enthalpy(temperature=Quantity(27, "degC"), relative_humidity=0.5).to("J/kg").magnitude
    h_out = air.specific_enthalpy(temperature=coil.air.T_out, humidity_ratio=coil.air.humidity_ratio_out).to("J/kg").magnitude
    omega_in = float(air.humidity_ratio(temperature=Quantity(27, "degC"), relative_humidity=0.5).magnitude)
    drained = coil.condensate.magnitude*4186*10         # leaving near 10 degC
    assert 2*(h_in - h_out) - drained == pytest.approx(coil.q.magnitude, rel=5e-3)
    assert coil.condensate.magnitude == pytest.approx(2*(omega_in - coil.air.humidity_ratio_out.magnitude), rel=1e-6)
    assert coil.q.magnitude == pytest.approx(6285*(coil.coolant.T_out.magnitude - 279.15), rel=1e-6)
    assert coil.q_sensible.magnitude + coil.q_latent.magnitude == pytest.approx(coil.q.magnitude)
    assert 0 < coil.wet_fraction < 1 and coil.q_latent.magnitude > 0 and coil.air.relative_humidity_out <= 1
    # condensing adds to what the same coil does with dry air at the same temperature
    dry = exchangers.CoolingCoil()
    dry.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(300.15, "K"), relative_humidity=0.05)
    dry.coolant(C=Quantity(6285, "W/K"), T_in=Quantity(279.15, "K"))
    dry.solve(hA_air=Quantity(8000, "W/K"), hA_coolant=Quantity(12000, "W/K"))
    assert coil.q.magnitude > dry.q.magnitude and coil.air.T_out.magnitude > dry.air.T_out.magnitude
    assert "wet fraction" in coil.table()
    with pytest.raises(ValueError, match="this is a cooling coil"):
        coil.coolant(C=Quantity(1000, "W/K"), T_in=Quantity(310, "K"))
        coil.solve(hA_air=Quantity(1, "W/K"), hA_coolant=Quantity(1, "W/K"))
    with pytest.raises(TypeError, match="or m_dot and c_p"):
        coil.coolant(T_in=Quantity(280, "K"))


# ------------------------------------------- the library's formulas, and sources

def test_shells_with_any_number_of_tube_passes_are_formulas_too():
    """The general entries, against the closed forms for the pass counts
    that have one, and against the limit of many passes"""
    for NTU, R in CASES:
        assert value(HT.tube_passes_shell_effectiveness, NTU_s=NTU, R_s=R, N=1) == pytest.approx(
            exchangers.arrangement_effectiveness("counterflow", NTU, R), rel=1e-10)
        assert value(HT.tube_passes_shell_effectiveness, NTU_s=NTU, R_s=R, N=3) == pytest.approx(
            value(HT.three_tube_pass_shell_effectiveness, NTU_s=NTU, R_s=R), rel=1e-9)
        assert value(HT.tube_passes_shell_effectiveness, NTU_s=NTU, R_s=R, N=4) == pytest.approx(
            value(HT.four_tube_pass_shell_effectiveness, NTU_s=NTU, R_s=R), rel=1e-9)
        assert value(HT.tube_passes_divided_flow_shell_effectiveness, NTU_s=NTU, R_s=R, N=4) == pytest.approx(
            value(HT.divided_flow_shell_effectiveness, NTU_s=NTU, R_s=R, tube_passes="four"), rel=1e-9)
        for shell, formula in (("E", HT.tube_passes_shell_effectiveness), ("J", HT.tube_passes_divided_flow_shell_effectiveness)):
            for passes in (5, 6, 9):
                assert value(formula, NTU_s=NTU, R_s=R, N=passes) == exchangers.arrangement_effectiveness(
                    "shell and tube", NTU, R, shell=shell, tube_passes=passes)
    # many tube passes: cross flow with both fluids mixed
    many = value(HT.tube_passes_shell_effectiveness, NTU_s=2, R_s=0.8, N=16)
    assert many == pytest.approx(exchangers.arrangement_effectiveness("cross flow", 2, 0.8, mixed="both"), abs=1e-3)
    with pytest.raises(ValueError, match="up to 16 tube passes"):
        exchangers.arrangement_effectiveness("shell and tube", 2, 0.8, tube_passes=17)


def test_the_solved_functions_do_bounded_work_whatever_they_are_given():
    """A root finder tries arguments far outside any exchanger's"""
    import time
    start = time.perf_counter()
    # a shell with two tube passes, without end: short of 1/R, at 2/(1 + R + sqrt(1 + R**2))
    assert _exchangers.one_pass_shell(1e12, 3.0, 2) == pytest.approx(2/(4 + math.sqrt(10)), rel=1e-6)
    assert math.isnan(_exchangers.one_pass_shell(2, 0.8, 40)) and math.isnan(_exchangers.divided_flow_shell(2, 0.8, 0))
    assert math.isnan(_exchangers.regenerator(-1, 2, 1, 1)) and math.isnan(_exchangers.conducting_wall(5, 2, 0.1, 1))
    assert 0 <= _exchangers.regenerator(1e12, 1e-12, 1, 1) <= 1e-3
    assert _exchangers.regenerator(1e12, 1e12, 0.5, 1e9) == pytest.approx(1, abs=1e-3)
    assert _exchangers.conducting_wall(1e12, 1, 1e12, 1e-9) == pytest.approx(0.5, abs=1e-3)
    assert list(_exchangers.regenerator([1, 5], 2, 1, 1)) == [_exchangers.regenerator(1, 2, 1, 1), _exchangers.regenerator(5, 2, 1, 1)]
    assert time.perf_counter() - start < 60


def test_the_regenerator_and_the_conducting_wall_are_close_to_many_more_cells():
    """Each combines the solutions with two numbers of cells, which is closer than either"""
    assert value(HT.periodic_regenerator_effectiveness, NTU_o=5, C_r=2) == pytest.approx(0.80857, abs=1e-5)
    assert value(HT.periodic_regenerator_effectiveness, NTU_o=6, C_r=1.2) == pytest.approx(
        _exchangers._regenerator_cells(6, 1.2, 1, 1, 400), abs=5e-5)
    assert value(HT.periodic_regenerator_effectiveness, NTU_o=8, C_r=1.2, C_ratio=0.7, hA_ratio=2) == pytest.approx(
        _exchangers._regenerator_cells(8, 1.2, 0.7, 2, 400), abs=5e-5)
    assert value(HT.conducting_wall_effectiveness, NTU=30, C_r=0.9, lambda_w=0.05) == pytest.approx(
        _exchangers._wall_cells(30, 0.9, 0.05, 1, 4000), abs=5e-5)
    assert value(HT.conducting_wall_effectiveness, NTU=300, C_r=1, lambda_w=0) == pytest.approx(300/301, abs=1e-5)
    # the formula goes the other way too: the size for an effectiveness
    NTU = HT.conducting_wall_effectiveness.evaluate("NTU", epsilon=0.9, C_r=1, lambda_w=0.02)
    assert value(HT.conducting_wall_effectiveness, NTU=float(NTU), C_r=1, lambda_w=0.02) == pytest.approx(0.9, abs=1e-6)


def test_a_copied_formula_carries_the_solutions():
    """The code a copied formula imports them from stands alone, and gives what the library's does"""
    space = {}
    exec(_exchangers.CODES["one_pass_shell"], space)
    assert "kilojoule" not in _exchangers.CODES["one_pass_shell"]
    assert space["one_pass_shell"](2, 0.8, 6) == _exchangers.one_pass_shell(2, 0.8, 6)
    assert space["divided_flow_shell"](1.5, 1.2, 3) == _exchangers.divided_flow_shell(1.5, 1.2, 3)
    assert space["regenerator"](5, 2, 1, 1) == _exchangers.regenerator(5, 2, 1, 1)
    assert space["conducting_wall"](20, 1, 0.02, 1) == _exchangers.conducting_wall(20, 1, 0.02, 1)
    assert "cross_flow_unmixed" in _exchangers.CODES and "one_pass_shell" not in _exchangers.CODES["cross_flow_unmixed"]


def names(result):
    return [formula.id for formula in result.formulas]


@pytest.mark.parametrize("options, C_hot, C_cold, expected", [
    (dict(arrangement="shell and tube"), 4200, 6270, ["shell_and_tube_effectiveness"]),
    (dict(arrangement="shell and tube", tube_passes=1), 4200, 6270, ["counterflow_effectiveness"]),
    (dict(arrangement="shell and tube", tube_passes=3), 4200, 6270, ["three_tube_pass_shell_effectiveness"]),
    (dict(arrangement="shell and tube", tube_passes=4, shells=2), 4200, 6270,
     ["four_tube_pass_shell_effectiveness", "multiple_shell_pass_effectiveness"]),
    (dict(arrangement="shell and tube", tube_passes=6), 4200, 6270, ["tube_passes_shell_effectiveness"]),
    (dict(arrangement="shell and tube", shell="J"), 4200, 6270, ["divided_flow_shell_effectiveness"]),
    (dict(arrangement="shell and tube", shell="J", tube_passes=3), 4200, 6270, ["tube_passes_divided_flow_shell_effectiveness"]),
    (dict(arrangement="shell and tube", shell="G"), 4200, 6270, ["split_flow_shell_effectiveness"]),
    (dict(arrangement="shell and tube", shell="H"), 4200, 6270, ["double_split_flow_shell_effectiveness"]),
    (dict(arrangement="cross flow"), 4200, 6270, ["cross_flow_unmixed_series_effectiveness"]),
    (dict(arrangement="cross flow", mixed="both"), 4200, 6270, ["cross_flow_both_mixed_effectiveness"]),
    (dict(arrangement="cross flow", mixed="hot"), 4200, 6270, ["cross_flow_cmin_mixed_effectiveness"]),
    (dict(arrangement="cross flow", mixed="cold"), 4200, 6270, ["cross_flow_cmax_mixed_effectiveness"]),
    (dict(arrangement="cross flow", mixed="cold"), 6270, 4200, ["cross_flow_cmin_mixed_effectiveness"]),
    (dict(arrangement="cross flow"), math.inf, 6270, ["single_stream_effectiveness"]),
    (dict(arrangement="counterflow"), 4200, 6270,
     ["counterflow_effectiveness", "log_mean_temperature_difference", "lmtd_rate_equation"]),
    (dict(arrangement="parallel flow"), 4200, 6270,
     ["parallel_flow_effectiveness", "log_mean_temperature_difference", "lmtd_rate_equation"]),
])
def test_an_exchanger_names_the_formulas_it_used(options, C_hot, C_cold, expected):
    """And each of them gives the exchanger's own answer"""
    options = dict(options)
    hx = HeatExchanger(options.pop("arrangement"), **options)
    with pytest.raises(RuntimeError, match="solve the exchanger first"):
        hx.formulas
    hx.hot(T=Quantity(400, "K")) if math.isinf(C_hot) else hx.hot(C=Quantity(C_hot, "W/K"), T_in=Quantity(400, "K"))
    hx.cold(C=Quantity(C_cold, "W/K"), T_in=Quantity(300, "K"))
    hx.solve(UA=Quantity(5000, "W/K"))
    assert names(hx) == expected
    relation = hx.formulas[0]
    assert relation.references, "the arrangement's relation has its source"
    if "epsilon" in relation.symbols and "NTU" in relation.symbols:      # on the smaller heat capacity rate
        given = dict(NTU=hx.NTU) if "C_r" not in relation.symbols else dict(NTU=hx.NTU, C_r=hx.C_r)
        assert value(relation, **given) == pytest.approx(float(hx.effectiveness), rel=1e-9)


def test_what_an_exchanger_used_is_in_the_sources():
    from kilojoule.references import _sources
    _sources.clear()
    try:
        hx = HeatExchanger("shell and tube", shell="G")
        hx.hot(C=Quantity(4200, "W/K"), T_in=Quantity(400, "K"))
        hx.cold(C=Quantity(6270, "W/K"), T_in=Quantity(300, "K"))
        assert "Shah" not in str(kj.Sources())
        hx.solve(UA=Quantity(5000, "W/K"))
        listed = str(kj.Sources())
        assert "Equations and correlations" in listed and "Shah" in listed
        assert "Temperature effectiveness, split-flow shell" in listed
        HT.periodic_regenerator_effectiveness(NTU_o=5, C_r=2)
        HT.conducting_wall_effectiveness(NTU=20, C_r=1, lambda_w=0.02)
        exchangers.correction_factor("cross flow", 0.6, 0.8)
        listed = str(kj.Sources())
        for words in ("Lambertson", "Kroeger", "Regenerator effectiveness, periodic operation solved",
                      "Effectiveness, cross flow, both fluids unmixed, exact"):
            assert words in listed
        # a formula evaluated by hand is listed the same way
        _sources.clear()
        HT.split_flow_shell_effectiveness.evaluate("P_s", NTU_s=1.2, R_s=0.7, tube_passes="two")
        by_hand = str(kj.Sources())
        _sources.clear()
        hx.solve(UA=Quantity(5000, "W/K"))
        assert str(kj.Sources()) == by_hand
    finally:
        _sources.clear()


def test_a_fluid_followed_from_end_to_end_names_the_log_mean_temperature_difference():
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
    condenser = HeatExchanger("counterflow")
    condenser.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
    condenser.cold(fluid=water, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    condenser.solve(pinch=Quantity(3, "delta_degC"))
    assert names(condenser) == ["log_mean_temperature_difference", "lmtd_rate_equation"]


def test_the_tower_and_the_coil_name_their_formulas():
    TH = F.thermo
    tower = exchangers.CoolingTower()
    tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
    tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
    tower.solve(NTU=1.5)
    assert names(tower) == ["merkel_number"]
    # the formula's four points against the tower's many
    air = kj.humidair.Properties()
    h_in = air.specific_enthalpy(temperature=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
    T_o, T_i = tower.water.T_out, Quantity(40, "degC").to("K")
    differences = {}
    for k, share in enumerate((0.1027, 0.4062, 0.5938, 0.8973), start=1):
        T = T_o + share*(T_i - T_o)
        differences[f"Dh_{k}"] = (air.specific_enthalpy(temperature=T, relative_humidity=1)
                                  - (h_in + Quantity(10*4.186/9, "kJ/kg/K")*(T - T_o)))
    assert value(TH.merkel_number, T_wi=T_i, T_wo=T_o, **differences) == pytest.approx(1.5, rel=5e-3)

    coil = exchangers.CoolingCoil()
    coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
    coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4190, "J/kg/K"), T_in=Quantity(6, "degC"))
    coil.solve(hA_air=Quantity(8000, "W/K"), hA_coolant=Quantity(12000, "W/K"))
    assert names(coil) == ["cooling_coil_surface_balance", "wet_surface_condensation_rate"]
    # at the coil's far end, where the coolant enters: the two formulas give a surface between the air and the
    # coolant, and vapor condensing on it
    omega_s = float(air.humidity_ratio(temperature=Quantity(9, "degC"), relative_humidity=1).magnitude)
    rate = TH.wet_surface_condensation_rate.evaluate("mdot_w", hA=Quantity(8, "kW/K"), omega=coil.air.humidity_ratio_out,
                                                     omega_s=omega_s, c_pm=Quantity(1.02, "kJ/kg/K"))
    assert rate.to("kg/s").magnitude > 0
    T_s = TH.cooling_coil_surface_balance.evaluate("T_s", hA_a=Quantity(8, "kW/K"), T_a=coil.air.T_out, mdot_w=rate,
                                                   Dh_w=Quantity(2480, "kJ/kg"), hA_c=Quantity(12, "kW/K"),
                                                   T_c=Quantity(6, "degC"))
    assert Quantity(6, "degC").to("K").magnitude < T_s.to("K").magnitude < coil.air.T_out.to("K").magnitude


# ------------------------------------------------------------------ figures

def test_every_heat_exchanger_formula_has_a_figure():
    """Each formula for a heat exchanger, and each one the exchanger tools
    name whatever it is filed under, shows a figure"""
    from kilojoule.exchangers import _Arrangement

    def about_exchangers(formula):
        values = formula.applies_to.values()
        return any("heat exchanger" in (value if isinstance(value, (list, tuple)) else [value]) for value in values)

    named = {"lmtd_correction_from_ntu", "log_mean_temperature_difference", "lmtd_rate_equation",
             "periodic_regenerator_effectiveness", "conducting_wall_effectiveness", "merkel_number",
             "cooling_coil_surface_balance", "wet_surface_condensation_rate"}
    options = [dict(name="counterflow"), dict(name="parallel flow")]
    options += [dict(name="cross flow", mixed=mixed) for mixed in ("neither", "both", "1", "2")]
    options += [dict(name="shell and tube", shell=shell, tube_passes=passes, shells=shells)
                for shell, most in (("E", 6), ("J", 6), ("G", 2), ("H", 2)) for passes in range(1, most + 1) for shells in (1, 2)]
    for option in options:
        for R in (0.0, 0.5, 2.0):
            named.update(name.split(".")[1] for name in _Arrangement(**option).formulas(R))
    checked = {formula_id: F.get(formula_id) for formula_id in F.ids() if about_exchangers(F.get(formula_id))}
    checked.update({name: F.get(name) for name in named})
    assert len(checked) >= 55
    without = sorted(name for name, formula in checked.items() if not formula.figures)
    assert not without, f"no figure: {', '.join(without)}"
