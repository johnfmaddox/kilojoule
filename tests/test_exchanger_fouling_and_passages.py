"""
Fouling in kj.exchangers.HeatExchanger, and kj.exchangers.Passage.

A fouling resistance is one more resistance in series, so a fouled exchanger
is checked against a clean one solved with the coefficient worked out by
hand. A passage's pressure drop is checked against the exact laminar
solutions for a round tube and for wide plates, and against Haaland's
explicit fit to Colebrook's equation. The steps of both reach the tools'
own answers.
"""

import logging
import math
import warnings

import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule import formulas as F
from kilojoule.display._steps import _Lines
from kilojoule.exchangers import HeatExchanger, Passage

U_CLEAN, R_F = 1200.0, 4e-4            # W/m^2/K, m^2 K/W
U_SERVICE = 1/(1/U_CLEAN + R_F)


def exchanger(arrangement="shell and tube", outlet=None, **options):
    hx = HeatExchanger(arrangement, **options)
    hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"),
              **({} if outlet is None else dict(T_out=Quantity(outlet, "degC"))))
    hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
    return hx


def condenser():
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
    hx = HeatExchanger("counterflow")
    hx.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
    hx.cold(fluid=water, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    return hx


def by_phase(hot, cold):
    return Quantity({"vapor": 150.0, "two-phase": 1500.0, "liquid": 700.0}[hot], "W/m^2/K")


# ------------------------------------------------------------------ fouling

def test_the_fouling_formula_gives_the_sources_example():
    """Lienhard and Lienhard's Example 2.13: a condenser of 4000 W/m^2/K
    falls to between 444 and 1176 with 0.0020 to 0.0006 m^2 K/W of fouling"""
    formula = F.get("fouled_overall_coefficient")
    U_c = Quantity(4000, "W/m^2/K")
    assert formula(U_c=U_c, Rprimeprime_f=Quantity(0.0006, "m^2*K/W")).to("W/m^2/K").magnitude == pytest.approx(1176, abs=0.5)
    assert formula(U_c=U_c, Rprimeprime_f=Quantity(0.0020, "m^2*K/W")).to("W/m^2/K").magnitude == pytest.approx(444, abs=0.5)
    found = formula.evaluate("Rprimeprime_f", U_c=U_c, U_f=Quantity(1176.4706, "W/m^2/K"))
    assert found.to("m^2*K/W").magnitude == pytest.approx(0.0006, rel=1e-6)


@pytest.mark.parametrize("options", [dict(arrangement="counterflow"), dict(arrangement="cross flow"),
                                     dict(arrangement="shell and tube", shell="J", tube_passes=3)],
                         ids=lambda o: " ".join(str(v) for v in o.values()))
def test_a_fouled_exchanger_is_a_clean_one_with_the_smaller_coefficient(options):
    fouled = exchanger(**options).solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"),
                                        fouling=Quantity(R_F, "m^2*K/W"))
    by_hand = exchanger(**options).solve(A=Quantity(8, "m^2"), U=Quantity(U_SERVICE, "W/m^2/K"))
    new = exchanger(**options).solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"))
    assert fouled.q.magnitude == pytest.approx(by_hand.q.magnitude, rel=1e-12)
    assert fouled.q.magnitude < new.q.magnitude
    assert fouled.U.magnitude == pytest.approx(U_SERVICE) and fouled.U_clean.magnitude == pytest.approx(U_CLEAN)
    assert fouled.cleanliness == pytest.approx(U_SERVICE/U_CLEAN)
    assert fouled.over_surface == pytest.approx(U_CLEAN*R_F)
    assert fouled.UA_clean.magnitude == pytest.approx(8*U_CLEAN)
    again = fouled.clean()
    assert again.q.magnitude == pytest.approx(new.q.magnitude, rel=1e-12) and again.cleanliness == 1.0
    assert "cleanliness = " in fouled.table() and "cleanliness" not in new.table()


def test_sizing_with_fouling_adds_the_extra_area():
    fouled = exchanger(outlet=80).solve(U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(R_F, "m^2*K/W"))
    clean = exchanger(outlet=80).solve(U=Quantity(U_CLEAN, "W/m^2/K"))
    assert clean.cleanliness == 1.0 and clean.over_surface == 0.0
    assert clean.A.magnitude == pytest.approx(clean.UA.magnitude/U_CLEAN)
    assert fouled.q.magnitude == pytest.approx(clean.q.magnitude) and fouled.UA.magnitude == pytest.approx(clean.UA.magnitude)
    assert fouled.A_clean.magnitude == pytest.approx(clean.A.magnitude)
    assert fouled.A.magnitude == pytest.approx(clean.A.magnitude*(1 + U_CLEAN*R_F))
    assert fouled.over_surface == pytest.approx(0.48)
    # built with that allowance, it does more than its duty while it is clean
    assert fouled.clean().q.magnitude > fouled.q.magnitude


def test_fouling_with_a_conductance_is_the_whole_resistance():
    fouled = exchanger("counterflow").solve(UA=Quantity(9, "kW/K"), fouling=Quantity(2e-5, "K/W"))
    in_service = 1/(1/9000 + 2e-5)
    by_hand = exchanger("counterflow").solve(UA=Quantity(in_service, "W/K"))
    assert fouled.UA.magnitude == pytest.approx(in_service) and fouled.q.magnitude == pytest.approx(by_hand.q.magnitude)
    assert fouled.UA_clean.magnitude == pytest.approx(9000) and fouled.cleanliness == pytest.approx(in_service/9000)
    assert fouled.clean().UA.magnitude == pytest.approx(9000)
    # with a coefficient too, the clean conductance is the area's
    both = exchanger().solve(UA=Quantity(9.6, "kW/K"), U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(R_F, "m^2*K/W"))
    area = exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(R_F, "m^2*K/W"))
    assert both.A.magnitude == pytest.approx(8) and both.q.magnitude == pytest.approx(area.q.magnitude)


def test_fouling_of_an_exchanger_whose_streams_change_phase():
    fouled = condenser().solve(pinch=Quantity(3, "delta_degC"), U=by_phase, fouling=Quantity(2e-4, "m^2*K/W"))
    clean = condenser().solve(pinch=Quantity(3, "delta_degC"), U=by_phase)
    assert fouled.q.magnitude == pytest.approx(clean.q.magnitude)
    # each zone's coefficient has the resistance added, so each needs more area
    for dirty, new in zip(fouled.zones, clean.zones):
        assert dirty["U"].magnitude == pytest.approx(1/(1/new["U"].magnitude + 2e-4))
        assert dirty["A"].magnitude == pytest.approx(new["A"].magnitude*new["U"].magnitude/dirty["U"].magnitude, rel=1e-9)
    assert fouled.A_clean.magnitude == pytest.approx(clean.A.magnitude, rel=1e-9)
    assert fouled.cleanliness == pytest.approx(clean.A.magnitude/fouled.A.magnitude, rel=1e-9)
    with pytest.raises(AttributeError, match="one overall coefficient"):
        fouled.U
    # cleaned, the same area brings the two temperatures closer than the 3 K it was sized for
    cleaned = fouled.clean()
    assert cleaned.A.magnitude == pytest.approx(fouled.A.magnitude, rel=1e-6)
    assert cleaned.q.magnitude >= fouled.q.magnitude and cleaned.pinch.magnitude < 3.0
    shown = fouled.steps().markdown()
    assert "cleanliness factor" in shown and "extra area for fouling" in shown and "U_{f}" in shown


def test_no_fouling_and_fouling_that_makes_no_sense():
    none = exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(0, "m^2*K/W"))
    plain = exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"))
    assert none.q.magnitude == pytest.approx(plain.q.magnitude, rel=1e-14) and none.cleanliness == 1.0
    with pytest.raises(TypeError, match="clean coefficient U"):
        exchanger().solve(q=Quantity(300, "kW"), fouling=Quantity(R_F, "m^2*K/W"))
    with pytest.raises(ValueError, match="negative"):
        exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(-1e-4, "m^2*K/W"))
    with pytest.raises(ValueError, match="K/W"):
        exchanger().solve(UA=Quantity(9000, "W/K"), fouling=Quantity(R_F, "m^2*K/W"))
    with pytest.raises(ValueError, match="m\\^2\\*K/W"):
        exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(2e-5, "K/W"))
    with pytest.raises(TypeError, match="needs the overall coefficient"):
        exchanger().solve(A=Quantity(8, "m^2"))


def test_a_fouled_exchanger_names_the_fouling_formulas():
    fouled = exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K"), fouling=Quantity(R_F, "m^2*K/W"))
    names = [formula.id for formula in fouled.formulas]
    assert names[0] == "shell_and_tube_effectiveness"
    assert names[1:] == ["fouled_overall_coefficient", "cleanliness_factor", "fouling_over_surface"]
    assert [citation.short for citation in fouled.formulas[1].citations] == ["Lienhard V and Lienhard IV (2024), Eq. 2.36"]
    assert "fouled_overall_coefficient" not in [formula.id for formula in exchanger().solve(A=Quantity(8, "m^2"), U=Quantity(U_CLEAN, "W/m^2/K")).formulas]


@pytest.mark.parametrize("given", ["area", "sized", "conductance", "both", "sized clean"])
def test_the_steps_of_a_fouled_exchanger_reach_its_answer(given):
    U, fouling = Quantity(U_CLEAN, "W/m^2/K"), Quantity(R_F, "m^2*K/W")
    hx = {"area": lambda: exchanger().solve(A=Quantity(8, "m^2"), U=U, fouling=fouling),
          "sized": lambda: exchanger(outlet=80).solve(U=U, fouling=fouling),
          "conductance": lambda: exchanger("counterflow").solve(UA=Quantity(9, "kW/K"), fouling=Quantity(2e-5, "K/W")),
          "both": lambda: exchanger().solve(UA=Quantity(9.6, "kW/K"), U=U, fouling=fouling),
          "sized clean": lambda: exchanger(outlet=80).solve(U=U)}[given]()
    steps = hx.steps()
    shown = steps.markdown()
    found = steps.values
    assert found["q"].to("W").magnitude == pytest.approx(hx.q.magnitude, rel=1e-6)
    assert found["UA"].to("W/K").magnitude == pytest.approx(hx.UA.magnitude, rel=1e-6)
    if given != "conductance":
        assert found["A"].to("m^2").magnitude == pytest.approx(hx.A.magnitude, rel=1e-6)
    if given != "sized clean":
        assert float(found["CF"]) == pytest.approx(float(hx.cleanliness), rel=1e-6)
    if given in ("area", "sized", "both"):
        assert float(found["OS"]) == pytest.approx(float(hx.over_surface), rel=1e-6)
        assert found["U_f"].to("W/m^2/K").magnitude == pytest.approx(U_SERVICE)
        assert "fouled_overall_coefficient" in steps.source and "Lienhard" in shown


# ----------------------------------------------------------------- passages

WATER = dict(rho=Quantity(992.3, "kg/m^3"), mu=Quantity(6.53e-4, "Pa*s"))


def test_laminar_flow_in_a_round_tube_is_hagen_poiseuille():
    tube = Passage(D=Quantity(10, "mm"), L=Quantity(2, "m")).solve(m_dot=Quantity(0.01, "kg/s"), rho=Quantity(870.0, "kg/m^3"), mu=Quantity(0.05, "Pa*s"))
    V = 0.01/(870*math.pi*0.01**2/4)
    assert tube.velocity.magnitude == pytest.approx(V)
    assert tube.Re == pytest.approx(870*V*0.01/0.05) and tube.Re < 2300
    assert tube.pressure_drop.magnitude == pytest.approx(32*0.05*2*V/0.01**2, rel=1e-12)
    assert tube.fittings_pressure_drop.magnitude == 0.0
    assert tube.pumping_power.magnitude == pytest.approx(tube.pressure_drop.magnitude*0.01/870)


def test_laminar_flow_between_wide_plates_takes_its_own_constant():
    """Plates a apart: the hydraulic diameter is 2a, f Re = 96, and the
    exact pressure drop is 12 mu L V/a^2"""
    a, width, L = 0.004, 0.2, 0.5
    plates = Passage(D=Quantity(2*a, "m"), L=Quantity(L, "m"), tubes=30, flow_area=Quantity(a*width, "m^2"), laminar=96).solve(m_dot=Quantity(0.3, "kg/s"), rho=Quantity(1000.0, "kg/m^3"), mu=Quantity(1e-3, "Pa*s"))
    V = 0.3/(1000*30*a*width)
    assert plates.velocity.magnitude == pytest.approx(V) and plates.Re < 2300
    assert plates.pressure_drop.magnitude == pytest.approx(12*1e-3*L*V/a**2, rel=1e-12)
    # the wetted surface: each channel's perimeter is four flow areas over the hydraulic diameter
    assert plates.surface_area.magnitude == pytest.approx(30*2*width*L)
    assert [formula.id for formula in plates.formulas] == ["tube_pass_velocity", "tube_passes_pressure_drop", "pumping_power"]


@pytest.mark.parametrize("roughness", [0.0, 0.045])
def test_turbulent_friction_is_colebrooks(roughness):
    tubes = Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=20, roughness=Quantity(roughness, "mm"))
    tubes.solve(m_dot=Quantity(6, "kg/s"), **WATER)
    Re, relative = tubes.Re, roughness/16
    assert Re > 4000
    # Colebrook's equation holds, and Haaland's explicit fit is within its 2 %
    assert 1/math.sqrt(tubes.f) == pytest.approx(-2.0*math.log10(relative/3.7 + 2.51/(Re*math.sqrt(tubes.f))), rel=1e-8)
    haaland = (-1.8*math.log10((relative/3.7)**1.11 + 6.9/Re))**-2
    assert tubes.f == pytest.approx(haaland, rel=0.02)
    head = 992.3*tubes.velocity.magnitude**2/2
    assert tubes.pressure_drop.magnitude == pytest.approx(float(tubes.f)*3/0.016*head, rel=1e-12)


def test_passes_put_the_tubes_in_series():
    one = Passage(D=Quantity(0.016, "m"), L=Quantity(3.0, "m"), tubes=40, K_pass=1.5).solve(m_dot=Quantity(6.0, "kg/s"), rho=Quantity(992.3, "kg/m^3"), mu=Quantity(6.53e-4, "Pa*s"))
    two = Passage(D=Quantity(0.016, "m"), L=Quantity(3.0, "m"), tubes=40, tube_passes=2, K_pass=1.5).solve(m_dot=Quantity(6.0, "kg/s"), rho=Quantity(992.3, "kg/m^3"), mu=Quantity(6.53e-4, "Pa*s"), efficiency=0.7)
    assert two.velocity.magnitude == pytest.approx(2*one.velocity.magnitude)
    head = 992.3*two.velocity.magnitude**2/2
    assert two.fittings_pressure_drop.magnitude == pytest.approx(2*1.5*head)
    assert two.friction_pressure_drop.magnitude == pytest.approx(2*float(two.f)*3.0/0.016*head)
    assert two.pressure_drop.magnitude == pytest.approx(two.friction_pressure_drop.magnitude + two.fittings_pressure_drop.magnitude)
    assert two.shaft_power.magnitude == pytest.approx(two.pumping_power.magnitude/0.7)
    assert one.shaft_power.magnitude == one.pumping_power.magnitude
    assert one.surface_area.magnitude == pytest.approx(math.pi*0.016*3.0*40) == two.surface_area.magnitude
    assert [formula.id for formula in two.formulas] == ["tube_pass_velocity", "moody_friction_factor",
                                                        "tube_passes_pressure_drop", "pumping_power"]
    assert "40 tubes in 2 passes" in two.table() and "shaft power" in two.table() and "shaft power" not in one.table()


def test_between_laminar_and_turbulent_flow_it_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tube = Passage(D=Quantity(0.01, "m"), L=Quantity(2.0, "m")).solve(m_dot=Quantity(0.024, "kg/s"), rho=Quantity(1000.0, "kg/m^3"), mu=Quantity(1e-3, "Pa*s"))
    assert 2300 < tube.Re < 4000
    assert any("outside its range" in str(warning.message) for warning in caught)
    assert "between laminar and turbulent" in tube.table()


def test_a_passage_that_makes_no_sense():
    with pytest.raises(ValueError, match="divided evenly"):
        Passage(D=Quantity(0.01, "m"), L=Quantity(1.0, "m"), tubes=5, tube_passes=2)
    with pytest.raises(ValueError, match="positive"):
        Passage(D=Quantity(-0.01, "m"), L=Quantity(1.0, "m"))
    with pytest.raises(ValueError, match="whole number"):
        Passage(D=Quantity(0.01, "m"), L=Quantity(1.0, "m"), tubes=2.5)
    with pytest.raises(ValueError, match="must be in m"):
        Passage(D=Quantity(1, "s"), L=Quantity(1.0, "m"))
    tube = Passage(D=Quantity(0.01, "m"), L=Quantity(1.0, "m"))
    with pytest.raises(RuntimeError, match="solve the passage first"):
        tube.pressure_drop
    with pytest.raises(ValueError, match="efficiency"):
        tube.solve(m_dot=Quantity(0.1, "kg/s"), rho=Quantity(1000.0, "kg/m^3"), mu=Quantity(1e-3, "Pa*s"), efficiency=1.2)
    with pytest.raises(ValueError, match="positive"):
        tube.solve(m_dot=Quantity(0.1, "kg/s"), rho=Quantity(1000.0, "kg/m^3"), mu=Quantity(0.0, "Pa*s"))


@pytest.mark.parametrize("options, flow", [
    (dict(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=40, tube_passes=2, roughness=Quantity(0.0015, "mm"), K_pass=1.5),
     dict(m_dot=Quantity(6, "kg/s"), efficiency=0.7, **WATER)),
    (dict(D=Quantity(10, "mm"), L=Quantity(2, "m")),
     dict(m_dot=Quantity(0.01, "kg/s"), rho=Quantity(870, "kg/m^3"), mu=Quantity(0.05, "Pa*s"))),
    (dict(D=Quantity(8, "mm"), L=Quantity(0.5, "m"), tubes=30, flow_area=Quantity(8, "cm^2"), laminar=96),
     dict(m_dot=Quantity(0.3, "kg/s"), rho=Quantity(1000, "kg/m^3"), mu=Quantity(1e-3, "Pa*s"))),
], ids=["turbulent", "laminar", "plates"])
def test_the_steps_of_a_passage_reach_its_answer(options, flow):
    passage = Passage(**options).solve(**flow)
    steps = passage.steps()
    shown = steps.markdown()
    found = steps.values
    assert found["V"].to("m/s").magnitude == pytest.approx(passage.velocity.magnitude, rel=1e-9)
    assert float(found["Re_D"]) == pytest.approx(float(passage.Re), rel=1e-9)
    assert float(found["f"]) == pytest.approx(float(passage.f), rel=1e-9)
    assert found["Delta_p"].to("Pa").magnitude == pytest.approx(passage.pressure_drop.magnitude, rel=1e-9)
    assert found["Wdot_pump"].to("W").magnitude == pytest.approx(passage.pumping_power.magnitude, rel=1e-9)
    if "efficiency" in flow:
        assert found["Wdot_shaft"].to("W").magnitude == pytest.approx(passage.shaft_power.magnitude, rel=1e-9)
    assert "tube_passes_pressure_drop" in steps.source and r"\Delta{}p" in shown


def test_a_line_of_a_cell_that_ends_in_a_solved_passage_shows_its_steps(caplog):
    tubes = Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=40, tube_passes=2)

    def shown(source):
        namespace = dict(tubes=tubes, Quantity=Quantity, **WATER)
        return _Lines(None, namespace=namespace, input_string=source, execute=True).cell_output

    with caplog.at_level(logging.WARNING):
        whole = shown("tubes.solve(m_dot=Quantity(6, 'kg/s'), rho=rho, mu=mu)")
        brief = shown("tubes  #[show=r]")
    assert not caplog.records
    assert r"\Delta{}p" in whole and r"\frac" in whole and whole == tubes.steps().markdown()
    assert r"\Delta{}p" in brief and len(brief) < len(whole)/2


def test_the_new_formulas_are_in_the_library_with_a_figure():
    for name, figure in (("fouled_overall_coefficient", "fouled_tube"), ("total_fouling_resistance", "fouled_tube"),
                         ("cleanliness_factor", "fouling_cleanliness"), ("fouling_over_surface", "fouling_cleanliness"),
                         ("tube_pass_velocity", "tube_passes"), ("tube_passes_pressure_drop", "tube_passes")):
        formula = F.get(name)
        assert [shown.file for shown in formula.figures] == [f"figures/{figure}.svg"], name
    # the two fouling resistances of a tube, on its outer area
    resistance, area, U = (lambda value: Quantity(value, "m^2*K/W")), (lambda value: Quantity(value, "m^2")), (
        lambda value: Quantity(value, "W/m^2/K"))
    total = F.get("total_fouling_resistance")(Rprimeprime_f_o=resistance(2e-4), Rprimeprime_f_i=resistance(4e-4),
                                              A_o=area(0.027), A_i=area(0.022))
    assert total.to("m^2*K/W").magnitude == pytest.approx(2e-4 + 4e-4*27/22)
    # the cleanliness factor and the extra area are two faces of U_c R_f
    CF = float(F.get("cleanliness_factor")(U_f=U(U_SERVICE), U_c=U(U_CLEAN)))
    assert float(F.get("fouling_over_surface")(U_c=U(U_CLEAN), Rprimeprime_f=resistance(R_F))) == pytest.approx(1/CF - 1)
