"""Tests for a solved group's solution written out with symbols
(kilojoule._showcalc.solution): where the
solver's report has it (``solver.solved_lines = "in report"``), each
unknown alone, as an expression of the names its equations read, then
with their values, then its value."""

import math

import pytest

import kilojoule
from kilojoule import Unknown, params
from kilojoule._showcalc import solution, solver, unknowns
from kilojoule.display import Calculations, numeric_to_string
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered", "no_plus_minus")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    # a test in another file may have left the tables set up for its own units
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")
    kilojoule._setup.configure_processes(kilojoule.processes, "thermo", "kSI", "K")
    tables = [kilojoule.states, kilojoule.processes]
    before = [(dict(t.dict), list(t._shown), set(t._removed)) for t in tables]
    yield
    unknowns.reset()
    params.reset(user_file=False)
    for table, (columns, shown, removed) in zip(tables, before):
        for name in set(table.dict) - set(columns):
            del table.dict[name]
        table._shown[:] = shown
        table._removed.clear()
        table._removed.update(removed)
        for column in table.dict.values():
            column.dict.clear()
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")
    kilojoule._setup.configure_processes(kilojoule.processes, "thermo", "kSI", "K")


def _report(source, solve=True, **values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "math": math, **values}
    output = Calculations(namespace=namespace, input_string=source, solve=solve, solved_lines="in report").cell_output
    return output, namespace


def _rows(output, name):
    """The rows of `name`'s solution in the report"""
    start = output.index(f"\\begin{{align}}\n  {name} &= ", output.index("**Solved**"))
    return output[start:output.index("\\end{align}", start)].split("\n")[1:-1]


def test_an_unknown_is_written_alone_with_symbols_then_values_then_its_value():
    output, namespace = _report("p*V == m*R*T_g\n", p=Quantity(100, "kPa"), V=Quantity(0.5, "m^3"),
                                m=Quantity(0.6, "kg"), R=Quantity(0.287, "kJ/kg/K"))
    assert _rows(output, "T_{g}") == [
        "  T_{g} &= \\frac{p \\cdot V}{m \\cdot R} \\\\",
        "    &= \\frac{100\\ \\mathrm{kPa} \\cdot 0.5\\ \\mathrm{m}^{3}}{0.6\\ \\mathrm{kg} \\cdot 0.287\\ "
        "\\frac{\\mathrm{kJ}}{\\left(\\mathrm{K} \\cdot \\mathrm{kg}\\right)}} \\\\",
        "    &= 290\\ \\mathrm{K}",  # ±76 K: 0.5 m^3 and 0.6 kg are ±0.1
    ]
    # the units work out in the value, which is the solver's own
    assert namespace["T_g"].to("K").magnitude == pytest.approx(100e3*0.5/(0.6*287))


def test_a_root_is_written_as_one_and_the_solvers_root_is_the_one_written():
    # both roots solve it; the positive one is within the bounds, and it's the one written
    output, namespace = _report("speed = Unknown('m/s', bounds=(0, 100))\nKE = m*speed**2/2\nKE == Quantity(100, 'J')\n",
                                m=Quantity(2, "kg"))
    rows = _rows(output, "\\mathrm{speed}")
    assert rows[0] == "  \\mathrm{speed} &= \\sqrt{2} \\cdot \\sqrt{\\frac{\\mathrm{KE}}{m}} \\\\"
    assert rows[-1] == "    &= 10.0\\ \\frac{\\mathrm{m}}{\\mathrm{s}}" and not rows[0].startswith("  \\mathrm{speed} &= -")
    assert namespace["speed"].to("m/s").magnitude == pytest.approx(10)


def test_a_natural_logarithm_is_written_ln():
    params["solver.time_limit"] = 60  # a busy computer can need more than 5 s, and it's then solved numerically
    output, _ = _report("z = Unknown('mm', bounds=(D, w))\n"
                        "S = kj.formulas.conduction_shape_factor(system='row of buried cylinders', D=D, z=z, w=w, L=L)\n"
                        "S == Quantity(1.2, 'm')\n", kj=kilojoule, D=Quantity(25, "mm"), w=Quantity(200, "mm"),
                        L=Quantity(1, "m"))
    rows = _rows(output, "z")
    assert len(rows) == 3 and "\\log" not in output
    assert "\\ln{\\left(" in rows[0] and "\\ln{\\left(" in rows[1]


def test_a_value_under_an_exponent_is_in_parentheses():
    output, _ = _report("Qdot = eps*sigma*A*(T_s**4 - T_sur**4)\nQdot == Quantity(500, 'W')\n", eps=0.8,
                        sigma=Quantity(5.67e-8, "W/m^2/K^4"), A=Quantity(2, "m^2"), T_sur=Quantity(300, "K"))
    symbolic, values, value = _rows(output, "T_{s}")
    assert symbolic == ("  T_{s} &= \\sqrt[4]{\\frac{\\dot{Q}}{\\mathrm{eps} \\cdot \\sigma \\cdot A} "
                        "+ T_{\\mathrm{sur}}^{4}} \\\\")
    assert "+ \\left( 300\\ \\mathrm{K} \\right)^{4}}" in values and "\\left( 0.8 \\right)" not in values
    assert value == "    &= 341.567\\ \\mathrm{K}"


def test_a_minus_sign_goes_where_its_written_by_hand():
    output, _ = _report("eta_c = 1 - T_L/T_H\neta_c == 0.4\n", T_L=Quantity(300, "K"))
    assert _rows(output, "T_{H}") == [
        "  T_{H} &= \\frac{T_{L}}{1 - \\eta_{c}} \\\\",
        "    &= \\frac{300\\ \\mathrm{K}}{1 - 0.4} \\\\",
        "    &= 500.0\\ \\mathrm{K}",
    ]


def test_a_value_the_equation_gives_is_its_value_alone():
    # q == 100 kJ/kg: nothing to rearrange, and no values to put in
    output, _ = _report("q_w == 100*kJ/kg\n", kJ=Quantity(1, "kJ").units, kg=Quantity(1, "kg").units)
    assert _rows(output, "q_{w}") == ["  q_{w} &= 100.0\\ \\frac{\\mathrm{kJ}}{\\mathrm{kg}}"]


def test_a_table_entry_is_a_name_like_any_other():
    import kilojoule.symbols as symbols

    T = symbols.T
    output, _ = _report("T[1] = Quantity(300, 'K')\nq_w = c_p*(T[2] - T[1])\nq_w == Quantity(100, 'kJ/kg')\n",
                        T=T, c_p=Quantity(1.005, "kJ/kg/K"))
    rows = _rows(output, "{ T }_{ 2 }")
    assert rows[0] == "  { T }_{ 2 } &= \\frac{q_{w}}{c_{p}} + { T }_{ 1 } \\\\" and rows[-1] == "    &= 399.502\\ \\mathrm{K}"


def test_two_unknowns_each_have_their_solution():
    output, namespace = _report("j_a + j_b == total\nj_a - j_b == gap\n", total=10, gap=4)
    half_total, half_gap = "\\frac{\\mathrm{total}}{2}", "\\frac{\\mathrm{gap}}{2}"
    first = _rows(output, "j_{a}")[0]
    assert first in (f"  j_{{a}} &= {half_total} + {half_gap} \\\\", f"  j_{{a}} &= {half_gap} + {half_total} \\\\")
    second = next(row for row in output.split("\n") if row.startswith("  j_{b} &= "))
    assert half_total in second and f"- {half_gap}" in second
    assert float(namespace["j_a"]) == pytest.approx(7) and float(namespace["j_b"]) == pytest.approx(3)


def test_what_cant_be_a_symbol_isnt_written():
    # a property lookup with the unknown in it, solved numerically: the report gives the value
    water = kilojoule.realfluid.Properties("Water")
    output, namespace = _report("h_w = water.h(T=T_w, x=0)\nh_w == Quantity(400, 'kJ/kg')\n", water=water)
    assert "numerically" in output and "T_{w} &= " in output
    assert namespace["T_w"].to("K").magnitude == pytest.approx(368.6, abs=1)


def test_a_cubic_or_quartic_isnt_written_out():
    # radiation with convection is a quartic in the temperature: its roots would fill the page and
    # sympy could spend the whole time limit on them, so the report gives the value and the equations
    output, namespace = _report(
        "T_r = Unknown('K', bounds=(200, 400))\nh_c*(T_air - T_r) == eps*sigma*(T_r**4 - T_sky**4)\n",
        h_c=Quantity(10, "W/m^2/K"), T_air=Quantity(300, "K"), T_sky=Quantity(250, "K"), eps=0.9,
        sigma=Quantity(5.67e-8, "W/m^2/K^4"))
    assert "**Solved**" in output and "T_{r} &= " in output and "\\sqrt" not in output
    T = namespace["T_r"].to("K").magnitude
    assert 10*(300 - T) == pytest.approx(0.9*5.67e-8*(T**4 - 250**4))
    x, a, b = __import__("sympy").symbols("x a b")
    assert solution._degree(a*x**4 + b*x - 1, [x]) == 4
    assert solution._degree(a*x**4 - b, [x]) == 0  # one term with the unknown: a root to take
    assert solution._degree(a*x**2 + b*x - 1, [x]) == 2
    assert solution._degree(a*x**4 + sympy_sqrt(x), [x]) == 0  # not a polynomial: sympy decides


def sympy_sqrt(x):
    import sympy

    return sympy.sqrt(x)


def test_written_refuses_what_it_cant_check():
    # the writer never guesses: with no root that gives the solver's value, nothing is written
    registry_block = solver.Block(relations=[], variables=[])
    with pytest.raises(solution.NotWritten):
        solution.written(registry_block, [None], {}, str, numeric_to_string)
    assert solution.MOST == 3


def test_a_subtracted_term_comes_last_and_a_negative_temperature_is_in_parentheses():
    namespace = {"Quantity": Quantity, "Q": Quantity(500, "W"), "UA": Quantity(100, "W/K"),
                 "T_i": Quantity(20, "degC"), "T_o": Quantity(-5, "degC"), "Unknown": Unknown}
    output = Calculations(namespace=namespace, input_string="T_a = Unknown('degC')\nT_b = Unknown('degC')\n"
                          "Q == UA*(T_i - T_a)\nQ == UA*(T_b - T_o)\n",
                          solve=True).cell_output
    assert "&= T_{i} - \\frac{Q}{\\mathrm{UA}} \\\\" in output
    assert "+ \\left( -5\\ \\mathrm{{}^{\\circ}C} \\right)" in output


def test_the_written_solution_follows_the_show_letters():
    def report(show):
        unknowns.reset()
        namespace = {"Quantity": Quantity, "F": Quantity(500.0, "N"), "k_s": Quantity(100.0, "N/m"),
                     "Unknown": Unknown}
        output = Calculations(namespace=namespace, input_string="y = Unknown('m')\nF == k_s*y\n", solve=True, show=show).cell_output
        return output[output.index("**Solved**"):]

    # the \u00b1 on the result alone, on the values put in, and on neither
    assert report("snru").count(r"\pm") == 1
    assert report("snuru").count(r"\pm") == 3
    assert r"\pm" not in report("snr")
    # without the numbers substituted, or without the symbols
    assert "k_{s}" in report("sr") and "500" not in report("sr") and "500" in report("snr")
    assert r"\frac{F}" not in report("nr") and "500" in report("nr")
