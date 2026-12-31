"""
The steps of kj.exchangers' tools: the lines that do by hand, with the
formula library's formulas, what a solved exchanger did. They reach the
exchanger's own answer for each arrangement, sized or rated; they are shown
as a %%kilojoule cell shows calculations, with the stages asked for; and a
line of such a cell that ends in a solved exchanger shows them.
"""

import logging
import math

import pytest

import kilojoule as kj
from kilojoule import Quantity, exchangers
from kilojoule.display._steps import Steps, _Lines
from kilojoule.exchangers import HeatExchanger


def exchanger(options, given, C_hot=4.2, C_cold=6.27):
    """An exchanger of the guide's two streams, solved from `given`: 'UA', 'outlet', 'q', 'effectiveness' or 'area'"""
    options = dict(options)
    hx = HeatExchanger(options.pop("arrangement"), **options)
    outlet = dict(T_out=Quantity(110, "degC")) if given == "outlet" else {}
    if math.isinf(C_hot):
        hx.stream("hot", C=math.inf, T_in=Quantity(150, "degC"))
    else:
        hx.stream("hot", C=Quantity(C_hot, "kW/K"), T_in=Quantity(150, "degC"), **outlet)
    hx.stream("cold", m_dot=Quantity(C_cold/4.18, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
    return hx.solve(**{"UA": dict(UA=Quantity(5, "kW/K")), "outlet": {}, "q": dict(q=Quantity(150, "kW")),
                       "effectiveness": dict(effectiveness=0.4),
                       "area": dict(A=Quantity(10, "m^2"), U=Quantity(500, "W/m^2/K"))}[given])


def agrees(hx, steps):
    """The steps' last values are the exchanger's"""
    found = steps.values
    assert found["q"].to("W").magnitude == pytest.approx(hx.q.magnitude, rel=1e-6)
    assert found["UA"].to("W/K").magnitude == pytest.approx(hx.UA.magnitude, rel=1e-6)
    assert found["epsilon"] == pytest.approx(hx.effectiveness, rel=1e-6)
    for name, stream in (("T_h_out", hx.hot), ("T_c_out", hx.cold)):
        if math.isfinite(stream.C):
            assert found[name].to("K").magnitude == pytest.approx(stream.T_out.magnitude, abs=1e-4)


ARRANGEMENTS = [
    dict(arrangement="counterflow"), dict(arrangement="parallel flow"), dict(arrangement="cross flow"),
    dict(arrangement="cross flow", mixed="both"), dict(arrangement="cross flow", mixed="hot"),
    dict(arrangement="shell and tube"), dict(arrangement="shell and tube", tube_passes=3, shell_fluid="cold"),
    dict(arrangement="shell and tube", tube_passes=5), dict(arrangement="shell and tube", shell="J", shells=2),
    dict(arrangement="shell and tube", shell="G", shell_fluid="cold"), dict(arrangement="shell and tube", shell="H", tube_passes=1),
    dict(arrangement="shell and tube", tube_passes=2, shells=2), dict(arrangement="shell and tube", tube_passes=1, shells=2),
]


@pytest.mark.parametrize("given", ["UA", "outlet"])
@pytest.mark.parametrize("options", ARRANGEMENTS, ids=lambda o: " ".join(str(v) for v in o.values()))
def test_the_steps_reach_the_exchangers_answer(options, given):
    for rates in ((4.2, 6.27), (6.27, 4.2)):
        hx = exchanger(options, given, *rates)
        steps = hx.steps()
        steps.markdown("r")
        agrees(hx, steps)
        for formula in hx.formulas[:1]:
            assert f"formulas.{formula.id}" in steps.source, "the steps use the formula the exchanger names"


@pytest.mark.parametrize("given", ["q", "effectiveness", "area"])
def test_the_steps_start_from_what_the_exchanger_was_given(given):
    hx = exchanger(dict(arrangement="shell and tube"), given)
    steps = hx.steps()
    steps.markdown("r")
    agrees(hx, steps)
    assert ({"q": "q", "effectiveness": "epsilon", "area": "A"}[given]) in steps.given


def test_a_stream_at_one_temperature_and_plain_numbers():
    hx = exchanger(dict(arrangement="cross flow"), "UA", C_hot=math.inf)
    steps = hx.steps()
    steps.markdown("r")
    assert "single_stream_effectiveness" in steps.source and "C_r" not in steps.source
    assert steps.values["q"].to("W").magnitude == pytest.approx(hx.q.magnitude, rel=1e-6)
    assert "T_h_out" not in steps.values
    # numbers without units are in SI, and the steps show them so
    plain = HeatExchanger("counterflow")
    plain.stream("hot", C=4200, T_in=400)
    plain.stream("cold", C=6270, T_in=300)
    plain.solve(UA=5000)
    steps = plain.steps()
    steps.markdown("r")
    agrees(plain, steps)
    assert str(steps.given["T_h_in"].units) == "K"


def test_the_stages_shown_are_the_ones_asked_for():
    hx = exchanger(dict(arrangement="shell and tube"), "UA")
    steps = hx.steps()
    assert isinstance(steps, Steps) and str(steps) == steps.source and "lines" in repr(steps)
    full, short = steps.markdown("snr"), steps.markdown("r")
    assert r"\sqrt" in full and r"\sqrt" not in short, "the relation in symbols is the s stage"
    assert len(short) < len(full)
    assert "Kays and London" in full, "the formula's source is under its line"
    assert steps._repr_markdown_() == steps.markdown()
    with pytest.raises(RuntimeError, match="solve the exchanger first"):
        HeatExchanger().steps()


def test_a_line_of_a_cell_that_ends_in_a_solved_exchanger_shows_its_steps(caplog):
    hx = HeatExchanger("shell and tube")
    hx.stream("hot", C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
    hx.stream("cold", m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))

    def shown(source):
        return _Lines(None, namespace=dict(hx=hx, Quantity=Quantity), input_string=source, execute=True).cell_output

    with caplog.at_level(logging.WARNING):
        whole = shown("hx.solve(UA=Quantity(9, 'kW/K'))")
        brief = shown("hx.solve(UA=Quantity(9, 'kW/K'))  #[show=r]")
        again = shown("hx")
    assert not caplog.records, "show= on such a line is taken, not warned about"
    assert r"\epsilon" in whole and r"\sqrt" in whole and whole == again
    assert r"\sqrt" not in brief and r"T_{c,\mathrm{out}}" in brief and len(brief) < len(whole)/2
    assert whole == hx.steps().markdown()


def test_fluids_that_are_looked_up_show_a_parts_equations_and_the_zones():
    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
    condenser = HeatExchanger("counterflow")
    condenser.stream("hot", fluid=r134a, m_dot=0.05, p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
    condenser.stream("cold", fluid=water, m_dot=0.4, p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    condenser.solve(pinch=Quantity(3, "delta_degC"))
    text = condenser.steps().markdown("sr")
    assert r"\Delta{}T_{\mathrm{lm}}" in text and "| two-phase | liquid |" in text and "| heat rate | 11.014 kW |" in text


def test_the_tower_and_the_coil_show_their_equations_and_results():
    tower = exchangers.CoolingTower()
    with pytest.raises(RuntimeError, match="solve the tower first"):
        tower.steps()
    tower.water(m_dot=10, T_in=Quantity(40, "degC"))
    tower.air(m_dot=9, T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
    tower.solve(NTU=1.5)
    text = tower.steps().markdown("sr")
    assert r"\mathrm{Me}" in text and "Merkel (1925)" in text and "| water outlet | 29.22 °C |" in text
    coil = exchangers.CoolingCoil()
    coil.air(m_dot=2, T_in=Quantity(27, "degC"), relative_humidity=0.5)
    coil.coolant(m_dot=1.5, c_p=4190, T_in=Quantity(6, "degC"))
    coil.solve(hA_air=8000, hA_coolant=12000)
    text = coil.steps().markdown("sr")
    assert r"\dot{m}_w" in text and "Threlkeld (1970)" in text and "| condensate | 0.00576 kg/s |" in text
    assert hasattr(type(tower), "_kj_steps_") and hasattr(type(coil), "_kj_steps_")
