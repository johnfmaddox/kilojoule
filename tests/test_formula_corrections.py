# -*- coding: utf-8 -*-
"""Tests of formulas whose texts state how they compare with something: the
numbers in a note are worked out here another way, so the note can't say
what the formula doesn't do. With them, the calls that leave a symbol out
because an intermediate takes its place, and templates for one case."""

import math
import re

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, flow, formulas


def number(value, units=""):
    """A result as a plain number in `units`"""
    value = value.to(units) if hasattr(value, "to") else value
    value = getattr(value, "magnitude", value)
    return float(getattr(value, "nominal_value", value))


# ------------------------------------------------------- an intermediate in a symbol's place


@pytest.mark.parametrize("geometry, size", [("plane wall", "L"), ("cylinder", "r_o"), ("sphere", "r_o")])
def test_the_fourier_number_stands_for_the_time_it_is_worked_out_from(geometry, size):
    at = dict(zeta_1=1.4, T_i=Quantity(400, "degC"), T_inf=Quantity(50, "degC"), geometry=geometry)
    alpha, length, t = Quantity(4e-6, "m^2/s"), Quantity(50, "mm"), Quantity(331.25, "s")
    given = formulas.one_term_center_temperature(Fo=0.53, **at)
    assert number(given, "K") == pytest.approx(
        number(formulas.one_term_center_temperature(alpha=alpha, t=t, **{size: length}, **at), "K"))
    assert hasattr(given, "units")  # a temperature, not a function of a time that isn't in the problem
    # with the time left out and nothing in its place, it's still a function of the time
    of_time = formulas.one_term_center_temperature(alpha=alpha, **{size: length}, **at)
    assert number(of_time(t), "K") == pytest.approx(number(given, "K"))


def arguments(code):
    """The arguments a template lists that a call must give"""
    return set(re.findall(r"^    (\w+)=", code, re.M))


def test_a_template_for_a_case_leaves_out_what_only_other_cases_use():
    buried = arguments(formulas.conduction_shape_factor.template(system="buried horizontal cylinder"))
    assert buried == {"D", "z", "L", "system"}  # not the square channel's W and w, which its own condition tests
    channel = arguments(formulas.conduction_shape_factor.template(system="square channel"))
    assert channel == {"W", "w", "L", "system"}
    cylinder = arguments(formulas.one_term_center_temperature.template(geometry="cylinder"))
    assert "r_o" in cylinder and "L" not in cylinder  # the plane wall's half-thickness, in its Fourier number
    every = formulas.one_term_center_temperature.template()
    assert re.search(r"L=\.\.\.,.*only when geometry = plane wall", every)


def test_a_case_that_is_a_constant_needs_nothing_it_doesnt_use():
    gap = dict(k_eff=Quantity(0.1, "W/m/K"), T_i=Quantity(400, "K"), T_o=Quantity(300, "K"),
               r_i=Quantity(50, "mm"), r_o=Quantity(60, "mm"))
    assert number(formulas.concentric_gap_heat_rate(geometry="spheres", **gap), "W") == pytest.approx(37.699, rel=1e-4)
    with pytest.raises(TypeError, match="L"):
        formulas.concentric_gap_heat_rate(geometry="cylinders", **gap)
    assert number(formulas.dropwise_condensation(T_sat=Quantity(400, "K")), "W/m^2/K") == pytest.approx(255510)
    assert number(formulas.tube_flow_sherwood(Re_D=1000, Sc=0.6)) == 3.66


# ------------------------------------------------------- what the notes say


def test_a_positive_flow_between_streamlines_crosses_from_left_to_right():
    stream = flow.uniform(U=Quantity(2, "m/s"))  # toward +x
    zero, one = Quantity(0, "m"), Quantity(1, "m")
    # looking from y = 0 toward y = 1, +x is on the right
    assert number(stream.flow_rate({"x": zero, "y": zero}, {"x": zero, "y": one}), "m^2/s") == pytest.approx(2)
    assert "from left to right" in formulas.stream_function_flow_rate.notes[0]


def test_the_cylinders_drag_is_what_its_note_says():
    assert number(formulas.cylinder_drag_coefficient(Re_D=1000)) == pytest.approx(1.10)
    assert number(formulas.cylinder_drag_coefficient(Re_D=1e5)) == pytest.approx(1.00, abs=0.006)


def test_the_all_range_plate_differs_from_the_laminar_one_as_it_says():
    def ratio(Ra):
        return (number(formulas.churchill_chu_vertical_plate(Ra_L=Ra, Pr=0.7))
                / number(formulas.churchill_chu_vertical_plate_laminar(Ra_L=Ra, Pr=0.7)))

    assert ratio(1e4) == pytest.approx(0.93, abs=0.005)
    assert ratio(1e7) == pytest.approx(1.05, abs=0.006)
    assert ratio(1e9) == pytest.approx(4/3, abs=0.01)


def channel(ratio, cells):
    """The shape factor, for a unit of length, of a square channel whose
    outer width is `ratio` times its inner one, by finite volumes on a
    quarter of it with `cells` across half the inner width"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    size = round(cells*ratio)
    at = {}
    for i in range(size):
        for j in range(size):
            if i > cells or j > cells:
                at[i, j] = len(at)
    rows, columns, values, right = [], [], [], np.zeros(len(at))
    for (i, j), row in at.items():
        total = 0
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p, q = i + di, j + dj
            if p < 0 or q < 0:
                continue
            link = 0.5 if (dj == 0 and j == 0) or (di == 0 and i == 0) else 1.0  # along a line of symmetry
            total += link
            if size in (p, q):  # the outer surface, at 0
                continue
            if (p, q) not in at:  # the inner surface, at 1
                right[row] += link
                continue
            rows.append(row), columns.append(at[p, q]), values.append(-link)
        rows.append(row), columns.append(row), values.append(total)
    T = spsolve(coo_matrix((values, (rows, columns))).tocsr(), right)
    return 8*sum((0.5 if j == 0 else 1.0)*T[at[size - 1, j]] for j in range(size))


@pytest.mark.parametrize("ratio, cells, above", [(1.2, 20, 4), (1.4, 20, 7), (2, 12, 3), (5, 5, 5), (10, 3, 6)])
def test_the_square_channels_fits_are_above_the_exact_value_as_stated(ratio, cells, above):
    coarse, fine = channel(ratio, cells), channel(ratio, 2*cells)
    gain = 2**(4/3)  # the error falls as the spacing to the 4/3, at the channel's corners
    exact = (gain*fine - coarse)/(gain - 1)
    if ratio == 2:
        assert exact == pytest.approx(10.2341, rel=2e-4)  # known in closed form
    one = Quantity(1, "m")
    fit = number(formulas.conduction_shape_factor(W=ratio*one, w=one, L=one, system="square channel"), "m")
    assert 100*(fit/exact - 1) == pytest.approx(above, abs=0.6)
    if ratio <= 5:
        assert 8/(ratio - 1) + 2.16 == pytest.approx(exact, rel=0.01)  # plane walls and edges


def test_the_evaporating_surfaces_example_agrees_with_itself():
    example = formulas.evaporative_cooling_partial_pressure.examples[0]
    given = {**example["given"]} if "given" in example else {**example.given}
    drop = Quantity(given["T_inf"]) - Quantity(given["T_s"])
    assert drop.magnitude == pytest.approx(11.998, abs=0.01)


# ------------------------------------------------------- the expansion coefficient


def test_the_expansion_coefficient_is_the_densitys_slope():
    air, water, p = kj.realfluid.Properties("air"), kj.realfluid.Properties("water"), Quantity(1, "atm")
    for fluid, T in ((air, 300.0), (water, 300.0), (water, 275.15)):
        low, high = (number(fluid.rho(T=Quantity(T + d, "K"), p=p), "kg/m^3") for d in (-0.05, 0.05))
        slope = -(high - low)/0.1/((high + low)/2)
        assert number(fluid.beta(T=Quantity(T, "K"), p=p), "1/K") == pytest.approx(slope, rel=1e-3, abs=1e-8)
    assert number(water.beta(T=Quantity(275.15, "K"), p=p), "1/K") < 0  # colder than 4 °C, water shrinks as it warms
    assert number(air.beta(T=Quantity(300, "K"), p=p), "1/K") == pytest.approx(1/300, rel=0.005)
    two = air.isobaric_expansion_coefficient(T=Quantity(np.array([300.0, 400.0]), "K"), p=p)
    assert two.shape == (2,) and two.check("1/[temperature]")


def test_a_mixture_of_liquid_and_vapor_has_no_expansion_coefficient():
    water = kj.realfluid.Properties("water")
    T = Quantity(100, "degC")
    assert number(water.beta(T=T, x=0), "1/K") == pytest.approx(7.506e-4, rel=1e-3)
    assert math.isfinite(number(water.beta(T=T, x=1), "1/K"))
    for given in (dict(T=T, x=0.5), dict(p=Quantity(1, "atm"), h=Quantity(1500, "kJ/kg"))):
        with pytest.raises(ValueError, match="liquid and vapor"):
            water.beta(**given)
    with pytest.raises(ValueError, match="incompressible"):
        kj.realfluid.Properties("INCOMP::MEG-50%").beta(T=Quantity(300, "K"), p=Quantity(1, "atm"))


# ------------------------------------------------------- a formula written out in a cell


@pytest.fixture
def cell():
    """A function that runs the lines of a ``%%kilojoule`` cell in a
    notebook of its own, and gives what it shows and the names it leaves"""
    import textwrap

    from kilojoule._showcalc import unknowns
    from kilojoule.display import Calculations

    unknowns.reset()
    names = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", names)

    def run(source, **options):
        return Calculations(namespace=names, input_string=textwrap.dedent(source), **options).cell_output, names

    yield run
    unknowns.reset()


def plain(latex):
    """LaTeX without what only spaces and sets upright"""
    latex = re.sub(r"\\mathrm\{\{\}\^\{\\circ\}([CFR])\}", r"deg\1", latex)
    return re.sub(r"\\mathrm\{([^{}]*)\}|\\ |\s+", lambda m: m.group(1) or "", latex)


def test_a_ratio_of_temperatures_in_degC_is_shown_in_kelvins(cell):
    text, names = cell("""\
        T_H = Quantity(500, "degC")
        T_L = Quantity(25, "degC")
        eta_C = kj.formulas.carnot_efficiency(T_L=T_L, T_H=T_H)
    """)
    assert r"1-\frac{298.15K}{773.15K}" in plain(text)
    assert number(names["eta_C"]) == pytest.approx(1 - 298.15/773.15)
    assert "25degC}{" not in plain(text)


def test_two_units_of_temperature_in_one_ratio_become_one(cell):
    text, _ = cell("""\
        T_H = Quantity(500, "degC")
        T_L = Quantity(80, "degF")
        eta_C = kj.formulas.carnot_efficiency(T_L=T_L, T_H=T_H)
    """)
    assert r"\frac{299.82K}{773.15K}" in plain(text)
    text, _ = cell("""\
        T_H = Quantity(900, "degF")
        T_L = Quantity(80, "degF")
        eta_C = kj.formulas.carnot_efficiency(T_L=T_L, T_H=T_H)
        eta_D = kj.formulas.carnot_efficiency(T_L=T_L, T_H=Quantity(900, "degF"))
    """)
    assert plain(text).count(r"\frac{539.67degR}{1359.7degR}") == 2  # typed in the call, too


def test_a_temperature_raised_to_a_power_is_shown_in_kelvins(cell):
    text, _ = cell("""\
        T_s = Quantity(120, "degC")
        T_sur = Quantity(10, "degC")
        q_r = kj.formulas.small_surface_radiation_exchange(epsilon=0.9, A_s=Quantity(1, "m^2"), T_s=T_s, T_sur=T_sur)
        h_r = kj.formulas.radiation_coefficient(epsilon=0.9, T_s=T_s, T_sur=T_sur)
    """)
    shown = plain(text)
    assert r"{\left(393.15K\right)}^{4}-{\left(283.15K\right)}^{4}" in shown
    assert r"\left(393.15K+283.15K\right)" in shown  # a sum that's a factor


def test_a_difference_and_an_average_stay_in_degC(cell):
    text, names = cell("""\
        T_s = Quantity(120, "degC")
        T_inf = Quantity(10, "degC")
        T_f = kj.formulas.film_temperature(T_s=T_s, T_inf=T_inf)
        q = kj.formulas.newton_cooling(h=Quantity(10, "W/m^2/K"), A_s=Quantity(1, "m^2"), T_s=T_s, T_inf=T_inf)
    """)
    shown = plain(text)
    assert r"\frac{120degC+10degC}{2}" in shown and r"\left(120degC-10degC\right)" in shown
    assert number(names["T_f"], "K") == pytest.approx(338.15)


def test_a_temperature_plus_part_of_a_difference_stays_in_degC(cell):
    text, names = cell("""\
        T_inf = Quantity(50, "degC")
        T_i = Quantity(400, "degC")
        T = kj.formulas.lumped_capacitance_temperature(T_inf=T_inf, T_i=T_i, t=Quantity(10, "minute"), tau_t=Quantity(20, "minute"))
    """)
    assert "50degC+" in plain(text) and r"\left(400degC-50degC\right)" in plain(text)
    assert "323.15" not in text


def test_a_temperature_plus_a_heat_rate_over_a_conductance_stays_in_degC(cell):
    text, names = cell("""\
        T_inf = Quantity(-5, "degC")
        q_dot = Quantity(600, "W/m^3")
        L = Quantity(300, "mm")
        T_s = kj.formulas.generation_surface_temperature(T_inf=T_inf, q_dot=q_dot, L=L, h=Quantity(5, "W/m^2/K"), geometry="plane wall").to("degC")
        T_max = kj.formulas.plane_wall_generation_temperature(q_dot=q_dot, L=L, k=Quantity(1.4, "W/m/K"), T_s=T_s, x=Quantity(0, "m")).to("degC")
    """)
    assert "-5degC+" in plain(text) and "+31.0degC" in plain(text)
    assert "268.15" not in text and "304.15" not in text
    assert number(names["T_s"], "degC") == pytest.approx(31)


def test_a_temperature_less_the_freezing_point_is_absolute(cell):
    text, _ = cell("""\
        T = Quantity(30, "degC")
        h = kj.formulas.moist_air_enthalpy(T=T, omega=0.01)
    """)
    assert "303.15K-273.15K" in plain(text)


def test_terms_that_share_a_conversion_factor_keep_it_outside(cell):
    text, names = cell("""\
        L_eff = kj.formulas.heat_pipe_effective_length(L_e=Quantity(100, "mm"), L_a=Quantity(200, "mm"), L_c=Quantity(100, "mm"))
    """)
    assert plain(text).count(r"\frac{1m}{1000mm}") == 1
    assert number(names["L_eff"], "m") == pytest.approx(0.3)


def test_an_angle_left_at_its_default_is_shown_in_degrees(cell):
    text, names = cell("""\
        F_x = kj.formulas.jet_force_on_vane(rho=Quantity(998, "kg/m^3"), A=Quantity(5, "cm^2"), V=Quantity(30, "m/s"))
    """)
    assert "1.570796" not in text and r"\theta" in text and "90" in text
    assert number(names["F_x"], "N") == pytest.approx(449.1)


@pytest.mark.parametrize("declared", ['T_s = Unknown("K")', 'T_s = Unknown("degC")', ""])
def test_a_surface_energy_balance_in_degC_is_solved(cell, declared):
    text, names = cell(f"""\
        T_1 = Quantity(20, "degC")
        T_inf = Quantity(-5, "degC")
        T_sur = Quantity(-15, "degC")
        A_1 = Quantity(1, "m^2")
        {declared or "pass"}
        q_cond = kj.formulas.wall_conduction_heat_rate(k=Quantity(1, "W/m/K"), A=A_1, L=Quantity(200, "mm"), T_1=T_1, T_2=T_s, geometry="plane wall")
        q_conv = kj.formulas.newton_cooling(h=Quantity(10, "W/m^2/K"), A_s=A_1, T_s=T_s, T_inf=T_inf)
        q_rad = kj.formulas.small_surface_radiation_exchange(epsilon=0.9, A_s=A_1, T_s=T_s, T_sur=T_sur)
        q_cond == q_conv + q_rad
    """, solve=True)
    assert "Not solved" not in text
    from scipy.optimize import brentq

    T = brentq(lambda T: 5*(293.15 - T) - 10*(T - 268.15) - 0.9*5.670374419e-8*(T**4 - 258.15**4), 200, 400)
    assert number(names["T_s"], "K") == pytest.approx(T, abs=1e-3)
    assert number(names["q_cond"], "W") == pytest.approx(5*(293.15 - T), abs=1e-2)
    assert str(names["q_cond"].to("W").units) == str(Quantity(1, "W").units) == str(names["q_cond"].units)  # not m·W/mm
    assert not [cause for cause in _causes(names["T_s"]) if "typed" in cause]  # the Stefan-Boltzmann constant is exact


def _causes(value):
    from kilojoule._uncertainty import _core

    return [str(cause) for cause, _ in _core._by_cause(_core.tracked_in(value))]


def _solution(cell, name, source):
    """The rows of `name`'s solution, written out: with symbols, with
    values, and its value"""
    text, _ = cell(source, solve=True)
    found = text.index(f"\\begin{{align}}\n  {name} &= ", text.index("**Solved**"))
    rows = text[found:text.index("\\end{align}", found)].split("\n")[1:-1]
    return [row.split("&=", 1)[1].replace("\\mathrm{{}^{\\circ}C}", "degC").replace("\\mathrm{K}", "K") for row in rows]


_AIR = """\
    T_inf = Quantity(25, "degC")
    T_w = Quantity(80, "degC")
    A_s = Quantity(2, "m^2")
    """


def test_a_solved_formula_keeps_its_steps(cell):
    symbols, values, value = _solution(cell, "T_{s}", _AIR + """
    T_s = Unknown("degC")
    q = kj.formulas.newton_cooling(h=Quantity(20, "W/m^2/K"), A_s=A_s, T_s=T_s, T_inf=T_inf)
    q == Quantity(500, "W")
    """)
    assert symbols.rstrip("\\ ").endswith("+ T_{\\infty}")
    assert "+ 25\\ degC" in values and "298.15" not in values  # only added: as it's typed
    assert "37.5\\ degC" in value


def test_a_solved_formula_has_absolute_temperatures_where_it_multiplies_them(cell):
    symbols, values, value = _solution(cell, "T_{H}", """\
    T_L = Quantity(25, "degC")
    T_H = Unknown("degC")
    eta = kj.formulas.carnot_efficiency(T_L=T_L, T_H=T_H)
    eta == 0.5
    """)
    assert "\\frac{T_{L}}{1 - \\eta}" in symbols
    assert "298.15\\ K" in values and "degC" not in values
    assert "323.15\\ degC" in value


def test_every_temperature_of_a_solution_is_absolute_when_one_is(cell):
    _, values, *_ = _solution(cell, "q", _AIR + """
    T_s = Unknown("degC")
    q = kj.formulas.newton_cooling(h=Quantity(20, "W/m^2/K"), A_s=A_s, T_s=T_s, T_inf=T_inf)
    q == Quantity(10, "W/m^2/K")*A_s*(T_w - T_s)
    """)
    assert "298.15\\ K" in values and "353.15\\ K" in values and "degC" not in values  # T_w is in the cell's own equation


def test_a_solutions_temperatures_are_all_in_one_unit(cell):
    _, values, _ = _solution(cell, "h", _AIR + """
    h = Unknown("W/m^2/K")
    q = kj.formulas.newton_cooling(h=h, A_s=Quantity(1, "m^2"), T_s=T_w, T_inf=T_inf)
    q == Quantity(500, "W")
    """)
    temperatures = re.findall(r"([\d.]+)\\ (degC|K)(?![\w^])", values)
    assert len({unit for _, unit in temperatures}) == 1  # never one in °C and one in K


def test_a_rearranged_formula_takes_out_what_its_terms_share():
    turbine = formulas.turbine_isentropic_efficiency.solved_for("h_e")
    assert turbine.equation == "h_e = eta_t*(h_e_s - h_i) + h_i"
    h_e = turbine(h_i=Quantity(3000, "kJ/kg"), h_e_s=Quantity(2400, "kJ/kg"), eta_t=0.85)
    assert number(h_e, "kJ/kg") == pytest.approx(3000 - 0.85*600)


@pytest.mark.parametrize("units, text, latex", [
    ("m^(1/3)/s", "m^(1/3)/s", r"\frac{\mathrm{m}^{1/3}}{\mathrm{s}}"),
    ("W/m^(4/3)", "W/m^(4/3)", r"\frac{\mathrm{W}}{\mathrm{m}^{4/3}}"),
    ("MPa*m^0.5", "MPa⋅m⁰⋅⁵", r"\mathrm{MPa} \cdot \mathrm{m}^{0.5}"),
    ("m^0.37", "m⁰⋅³⁷", r"\mathrm{m}^{0.37}"),
])
def test_a_third_in_a_units_exponent_is_a_fraction(units, text, latex):
    found = Quantity(1.0, units).units
    assert f"{found:~P}" == text and f"{found:~L}" == latex
    assert Quantity(1, text).units == found  # and it reads back as the same units


@pytest.mark.parametrize("exponent, text", [
    (2, "2"), (-1.0, "-1"), (0.5, "0.5"), (1/3, "1/3"), (-4/3, "-4/3"), ("0.333333", "1/3"), (0.37, "0.37"),
    (0.09999999999999964, "0.1"), (1.5499999999999998, "1.55"), (2.9999999999999996, "3"), (0.123456789, "0.123456789"),
])
def test_an_exponent_is_written_short_without_changing_it(exponent, text):
    from kilojoule.units import exponent_text

    assert exponent_text(exponent) == text


def test_mannings_constant_is_shown_with_its_third(cell):
    text, names = cell("""\
        V_n = kj.formulas.manning(n=0.013, R_h=Quantity(0.5, "m"), S_0=0.001)
    """)
    assert "0.333" not in text and "0.666" not in text and "1/3" in text
    assert number(names["V_n"], "m/s") == pytest.approx(0.5**(2/3)*0.001**0.5/0.013, rel=1e-6)
