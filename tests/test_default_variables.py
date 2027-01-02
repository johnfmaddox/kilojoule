"""``t``, ``x``, ``y``, ``z`` and ``r`` used as independent variables
without being declared, and ``d(...)`` for ``kj.d(...)``"""

import ast
from unittest import mock

import pytest

import kilojoule as kj
from kilojoule import Quantity, _setup, params
from kilojoule._showcalc import calculus, default_variables, unknowns
from kilojoule.display import Calculations


@pytest.fixture
def notebook():
    """Makes a notebook's names after its first lines, for a preset"""
    import kilojoule.symbols as symbols

    def made(preset):
        unknowns.reset()
        kj.setup("thermo", quiet=True)
        namespace = {"kj": kj, **{name: getattr(symbols, name) for name in symbols.__all__}}
        with mock.patch.object(_setup, "_notebook_namespace", lambda depth=2: namespace):
            kj.setup(preset, quiet=True)
        return namespace

    yield made
    unknowns.reset()
    kj.setup("thermo", quiet=True)
    params.reset(user_file=False)
    unknowns.reset()


def run(namespace, source, solve=False):
    return Calculations(namespace=namespace, input_string=source, solve=solve).cell_output


def close(value, units, expected):
    assert value.to(units).magnitude == pytest.approx(expected)


# ---------------------------------------------------------------- variables


def test_a_derivative_makes_its_variable(notebook):
    names = notebook("heat transfer")
    shown = run(names, "g_0 = Quantity(10, 'm/s^2')\nh_1 = g_0*t**2/2\nV_1 = d(h_1)/d(t)")
    assert calculus.is_variable(names["t"]) and names["t"].units == kj.ureg.second
    assert "$t$ is an independent variable; used on lines 3 and 4; units s, its `solver.variables` setting" in shown
    run(names, "V_2 = kj.at(V_1, t=Quantity(2, 's'))")
    close(names["V_2"], "m/s", 20)


def test_an_integral_makes_its_variable_in_its_limits_units(notebook):
    names = notebook("heat transfer")
    shown = run(names, "L = Quantity(200, 'mm')\nF_1 = kj.Integral(Quantity(3, 'N/m')*x, (x, 0*L, L))")
    close(names["F_1"], "N*m", 3*0.2**2/2)
    assert names["x"].units == kj.ureg.mm and "units mm from `0 * L`" in shown


def test_an_unknown_can_be_of_a_variable_not_declared(notebook):
    names = notebook("heat transfer")
    run(names, "tau = Quantity(5, 'min')\nT_c = Unknown('K', of=t)\nd(T_c)/d(t) == -T_c/tau\n"
               "T_c(0*tau) == Quantity(400, 'K')", solve=True)
    close(names["T_c"](Quantity(5, "min")), "K", 400/2.718281828459045)


def test_it_is_a_variable_only_where_it_is_used_as_one(notebook):
    names = notebook("heat transfer")
    shown = run(names, "k_w = Quantity(2, 'W/m/K')\nR_w = z/k_w")
    assert "isn't defined" in shown and "z" not in names and "R_w" not in names


def test_a_name_that_is_given_a_value_keeps_it(notebook):
    names = notebook("heat transfer")
    run(names, "t = Quantity(3, 's')\nh_1 = Quantity(2, 'm/s')*t")
    close(names["h_1"], "m", 6)
    with pytest.raises(TypeError):
        run(names, "V_1 = d(h_1)/d(t)")
    run(names, "total = 0\nfor r in [1, 2]:\n    total = total + r")
    assert names["total"] == 3 and names["r"] == 2


def test_other_names_are_declared(notebook):
    names = notebook("heat transfer")
    shown = run(names, "V_1 = d(Quantity(2, '1/s')*eta)/d(eta)")
    assert "eta" not in names and "isn't defined" in shown


def test_the_setting_says_which_names_and_their_units(notebook):
    names = notebook("heat transfer")
    with params.context({"solver.variables": {"t": "min", "eta": "mm"}}):
        run(names, "q_1 = d(Quantity(2, '1/s')*eta)/d(eta)\nq_2 = d(Quantity(2, '1/s')*t)/d(t)")
    assert names["eta"].units == kj.ureg.mm and names["t"].units == kj.ureg.minute


def test_what_an_earlier_cell_left_is_worked_out(notebook):
    names = notebook("heat transfer")
    first = run(names, "g_0 = Quantity(10, 'm/s^2')\nh_1 = g_0*t**2/2\nE_1 = h_1*Quantity(3, 'N')")
    assert "isn't defined" in first and "h_1" not in names
    second = run(names, "V_1 = d(h_1)/d(t)")
    assert "$h_{1}$ and $E_{1}$, from an earlier cell, are functions of it" in second
    close(names["V_1"]/names["t"], "m/s^2", 10)


# ------------------------------------------------- an unknown, or a column


def test_an_equation_is_solved_for_it_in_another_cell(notebook):
    names = notebook("dynamics")
    run(names, "f_1 = Quantity(3, '1/m')*x**2\nm_1 = d(f_1)/d(x)")
    assert calculus.is_variable(names["x"])
    run(names, "v_0 = Quantity(10, 'm/s')\nt_f = Quantity(2, 's')\nx == v_0*t_f", solve=True)
    close(names["x"], "m", 20)
    run(names, "m_2 = kj.at(m_1, x=Quantity(2, 'm'))")  # m_1 is still a function of x
    close(names["m_2"], "", 12)


def test_an_equation_with_something_else_to_find_keeps_the_variable(notebook):
    names = notebook("dynamics")
    run(names, "f_1 = Quantity(3, '1/m')*x**2\nm_1 = d(f_1)/d(x)")
    run(names, "y_1 == 2*x", solve=True)
    assert calculus.is_variable(names["x"])


def test_an_indexed_name_is_still_the_tables(notebook):
    names = notebook("thermo")
    shown = run(names, "B_1 = kj.Integral(Quantity(2, '1/m')*x, (x, Quantity(0, 'm'), Quantity(3, 'm')))")
    assert "x is the `kj.states` column too: `x[...]` is still the table's" in shown
    run(names, "x[1] = 0.4\nx_2 = 2*x[1]\nB_2 = B_1*x[1]")
    assert kj.states.dict["x"][1].magnitude == 0.4
    close(names["x_2"], "", 0.8)
    close(names["B_2"], "m", 3.6)


def test_a_table_entry_is_found_after_its_name_is_a_variable(notebook):
    names = notebook("thermo")
    run(names, "B_1 = kj.Integral(Quantity(2, '1/m')*x, (x, Quantity(0, 'm'), Quantity(3, 'm')))")
    run(names, "h[2] = Quantity(1400, 'kJ/kg')\nh[2] == Quantity(400, 'kJ/kg') + x[2]*Quantity(2000, 'kJ/kg')", solve=True)
    assert kj.states.dict["x"][2].magnitude == pytest.approx(0.5)


def test_time_is_a_variable_and_a_column_in_dynamics(notebook):
    names = notebook("dynamics")
    run(names, "a_0 = Quantity(3, 'm/s^2')\nv_1 = d(a_0*t**2/2)/d(t)\nt[1] = Quantity(4, 's')\nv[1] = kj.at(v_1, t=t[1])")
    close(names["v"][1], "m/s", 12)


def test_time_is_the_variable_in_any_calculation_in_dynamics(notebook):
    names = notebook("dynamics")
    run(names, "s_1 = Quantity(3, 'm/s^2')*t**2/2")
    run(names, "v_1 = d(s_1)/d(t)")
    close(names["v_1"]/names["t"], "m/s^2", 3)
    names = notebook("thermo")  # a quality isn't a position
    with pytest.raises(TypeError, match="Column"):
        run(names, "h_m = Quantity(2000, 'kJ/kg')*x")


# ---------------------------------------------------------------- d(...)


def test_d_is_shown_as_kj_d_is(notebook):
    names = notebook("heat transfer")
    given = "h_1 = Quantity(3, 'm/s^2')*t**2\n"
    assert run(names, given + "V_1 = d(h_1)/d(t)") == run(names, given + "V_1 = kj.d(h_1)/kj.d(t)")


def test_d_alone_is_a_name_of_the_notebooks_own(notebook):
    names = notebook("heat transfer")
    assert names["d"] is kj.d
    shown = run(names, "A_1 = Quantity(3, 'm^2')\nV_1 = A_1*d")
    assert "isn't defined" in shown and "display form" not in shown
    run(names, "d = Quantity(3, 'mm')\nh_1 = Quantity(3, 'm/s^2')*t**2\nV_1 = d(h_1)/d(t)\nb_1 = 2*d")
    close(names["b_1"], "mm", 6)
    close(names["V_1"]/names["t"], "m/s^2", 6)


def test_d_is_solved_for(notebook):
    names = notebook("heat transfer")
    run(names, "d = Unknown('m')\nQuantity(3, 'm^2') == pi*d**2/4", solve=True)
    close(names["d"], "m", (12/3.141592653589793)**0.5)


def test_d_is_given_back_after_a_cell_that_reads_it(notebook):
    names = notebook("heat transfer")
    run(names, "b_1 = [d for d in (1, 2)]")
    assert names["d"] is kj.d


def test_d_can_be_a_courses_name_for_the_density(notebook):
    from kilojoule import symbols

    names = notebook("heat transfer")
    kj.setup("heat transfer", nomenclature={"density": {"symbol": "rho", "aliases": ["d"]}}, quiet=True)
    kj._setup.bind_names(names)
    assert names["d"] is symbols.d is kj.density and kj.d is not kj.density
    run(names, "d[1] = Quantity(3, 'kg/m^3')\nh_1 = Quantity(3, 'm/s^2')*t**2\nV_1 = d(h_1)/d(t)")
    close(kj.density[1], "kg/m^3", 3)
    close(names["V_1"]/names["t"], "m/s^2", 6)
    kj.setup("heat transfer", quiet=True)
    kj._setup.bind_names(names)
    assert names["d"] is symbols.d is kj.d and "d" in symbols.__all__


def test_d_is_the_derivative_after_a_figure_named_d(notebook):
    schemdraw = pytest.importorskip("schemdraw")
    names = notebook("heat transfer")
    names["d"] = schemdraw.Drawing(show=False)
    run(names, "h_1 = Quantity(3, 'm/s^2')*t**2\nV_1 = d(h_1)/d(t)")
    close(names["V_1"]/names["t"], "m/s^2", 6)


def test_a_function_of_the_notebooks_named_d_is_called(notebook):
    names = notebook("heat transfer")
    run(names, "def d(a):\n    return 2*a\nq_2 = d(3)")
    assert names["q_2"] == 6
    run(names, "q_3 = d(4)")
    assert names["q_3"] == 8


def test_d_in_an_equation_given_as_text(notebook):
    names = notebook("heat transfer")
    source = "h_1 = Quantity(3, 'm/s^2')*t**2"
    run(names, source + "\nV_1 = d(h_1)/d(t)")
    exec("found = kj.solve('V_9 = d(h_1)/d(t)')", names)
    close(names["V_9"]/names["t"], "m/s^2", 6)


@pytest.mark.parametrize("source, written", [
    ("V = d(h)/d(t)", "V = kj.d(h)/kj.d(t)"),
    ("V = kj.d(h)/kj.d(t)", "V = kj.d(h)/kj.d(t)"),
    ("δ = d(h)/d(t)  # d(x)", "δ = kj.d(h)/kj.d(t)  # d(x)"),
    ("A = pi*d**2/4", "A = pi*d**2/4"),
    ("a.d(h)", "a.d(h)"),
    ("s = 'd(h)'", "s = 'd(h)'"),
    ("V = (d(h)\n     /d(t))", "V = (kj.d(h)\n     /kj.d(t))"),
    ("d = lambda a: a\nb = d(2)", "d = lambda a: a\nb = d(2)"),
    ("V = d(h", "V = d(h"),
])
def test_only_a_call_of_d_is_written_out(source, written):
    assert default_variables.written_out(source, {"kj": kj, "d": kj.d}) == written


def test_the_names_used_as_variables():
    tree = ast.parse("V = kj.d(h)/kj.d(t)\nF = kj.Integral(f, (x, a, b))\nG = kj.Integral(f, y)\n"
                     "T = Unknown('K', of=(r, z))\nw = 3*q\nk = lambda: kj.d(h)/kj.d(p)")
    assert default_variables.used_as_variables(tree, {"kj": kj, "Unknown": kj.Unknown}) == {"t", "x", "y", "r", "z"}
