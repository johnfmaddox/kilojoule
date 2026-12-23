"""Tests for the solver (roadmap feature 4): a %%showcalc cell's
equations with unknowns, solved after each statement, symbolically or
numerically (D38); solved values written to the namespace or the table,
tagged with where they came from (D94), and cleared when a cell whose
equations gave them runs again, in any cell (D95)."""

import pytest

import kilojoule
from kilojoule import Unknown, params, styles
from kilojoule._showcalc import solver, unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

UNKNOWN = r"{\color{red}{\underline{"


@pytest.fixture(autouse=True)
def _fresh():
    """No unknowns, and kj.states as it was"""
    params.reset(user_file=False)
    unknowns.reset()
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


def _calc(source, namespace, solve=True, **kwargs):
    return Calculations(namespace=namespace, input_string=source, solve=solve, **kwargs)


def _namespace(**values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown}
    namespace.update(values)
    return namespace


def _heating(**more):
    return _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"), **more)


REASSIGNED = "h = c_p*(T_2 - T_1)\nq = h*2\nh = Quantity(100, 'kJ/kg')\n"


# ---------------------------------------------------------------- solving


def test_reassigning_an_unknown_solves_with_both_lines():
    # D31: line 2 and line 4 together give T_2; line 3 then gives q
    namespace = _heating()
    calc = _calc(REASSIGNED, namespace)
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 100 / 1.005)
    assert namespace["q"].to("kJ/kg").magnitude == pytest.approx(200)
    output = calc.cell_output
    assert "**Solved** lines 2 and 4 for $T_{2}$, symbolically" in output
    assert "**Solved** lines 3 and 4 for $q$, symbolically" in output
    assert styles.apply("solved", "T_{2}") + " &= 399.5" in output
    # nothing is left unknown
    assert "**Unknowns**" not in output


def test_solved_values_are_ordinary_values_with_where_they_came_from():
    namespace = _heating()
    _calc(REASSIGNED, namespace)
    registry = unknowns.registry(namespace)
    solved = registry.solved["T_2"]
    assert solved.value is namespace["T_2"]
    assert solved.method == "symbolic"
    assert sorted(rel.line for rel in solved.relations) == [2, 4]
    assert "T_2" not in registry.entries


def test_equations_in_any_order():
    namespace = _namespace()
    calc = _calc("a + b == 10\na - b == 2\nz = a*b\n", namespace)
    assert (namespace["a"], namespace["b"], namespace["z"]) == (pytest.approx(6), pytest.approx(4), pytest.approx(24))
    output = calc.cell_output
    assert "**Solved** lines 2 and 3 for $a$, $b$, symbolically" in output
    # a later line uses the solved values, in the solved style
    assert styles.apply("solved", "a") in output.split("**Solved**")[-1]


def test_a_line_after_the_unknowns_is_an_equation_too():
    # the solver runs after each statement: z waits for a and b
    namespace = _namespace()
    calc = _calc("z = a*b\na + b == 10\na - b == 2\n", namespace)
    assert namespace["z"] == pytest.approx(24)
    assert "for $z$" in calc.cell_output


def test_a_property_call_is_solved_numerically():
    kilojoule.setup("thermo", units="kSI", T="degC", quiet=True)
    states = kilojoule.states
    water = kilojoule.realfluid.Properties("Water")
    namespace = _namespace(states=states, water=water, T=states.dict["T"], p=states.dict["p"],
                           h=states.dict["h"])
    calc = _calc("p[1] = Quantity(200, 'kPa')\nh[1] = water.h(T=T[1], p=p[1])\n"
                 "h[1] == Quantity(400, 'kJ/kg')\n", namespace)
    T_1 = states.dict["T"].dict["1"]
    assert water.h(T=T_1, p=Quantity(200, "kPa")).to("kJ/kg").magnitude == pytest.approx(400, rel=1e-6)
    assert "**Solved** line 3 for ${ T }_{ 1 }$, numerically" in calc.cell_output
    assert unknowns.registry(namespace).solved["T[1]"].method == "numeric"


def test_symbolic_only_leaves_a_property_call_unsolved():
    kilojoule.setup("thermo", units="kSI", T="degC", quiet=True)
    states = kilojoule.states
    water = kilojoule.realfluid.Properties("Water")
    namespace = _namespace(states=states, water=water, T=states.dict["T"], p=states.dict["p"],
                           h=states.dict["h"])
    calc = _calc("p[1] = Quantity(200, 'kPa')\nh[1] = water.h(T=T[1], p=p[1])\n"
                 "h[1] == Quantity(400, 'kJ/kg')\n", namespace, solve="symbolic")
    assert "1" not in states.dict["T"].dict
    assert "**Not solved:** line 3 for ${ T }_{ 1 }$: line 3 can't be worked out with symbols" in calc.cell_output


def test_numeric_only():
    namespace = _namespace()
    calc = _calc("a + b == 10\na - b == 2\n", namespace, solve="numeric")
    assert (namespace["a"], namespace["b"]) == (pytest.approx(6), pytest.approx(4))
    assert "numerically" in calc.cell_output


def test_the_method_setting_applies():
    params["solver.enabled"] = True
    params["solver.method"] = "numeric"
    namespace = _namespace()
    calc = Calculations(namespace=namespace, input_string="a + b == 10\na - b == 2\n")
    assert "numerically" in calc.cell_output


def test_without_the_solver_nothing_is_solved():
    namespace = _heating()
    plain = _calc(REASSIGNED, namespace, solve=None).cell_output
    assert "T_2" not in namespace and "Solved" not in plain
    assert UNKNOWN + "T_{2}}}}" in plain


# ---------------------------------------------------------------- roots and bounds


def test_more_than_one_solution_is_never_picked_quietly():
    namespace = _namespace()
    calc = _calc("a**2 == 4\n", namespace)
    assert "a" not in namespace
    assert "**Not solved:** line 2 for $a$: it has more than one solution" in calc.cell_output
    assert "give a guess or bounds" in calc.cell_output


def test_a_guess_picks_the_nearest_solution():
    namespace = _namespace()
    calc = _calc("a = Unknown(guess=-1)\na**2 == 4\n", namespace)
    assert namespace["a"] == pytest.approx(-2)
    assert "the solution nearest the guess" in calc.cell_output


def test_bounds_pick_a_solution():
    namespace = _namespace()
    _calc("a = Unknown(bounds=(0, None))\na**2 == 4\n", namespace)
    assert namespace["a"] == pytest.approx(2)


def test_an_absolute_temperature_is_positive():
    namespace = _namespace()
    calc = _calc("T_s = Unknown('K')\nT_s**2 == Quantity(90000, 'K**2')\n", namespace)
    assert namespace["T_s"].to("K").magnitude == pytest.approx(300)
    assert "outside the bounds" in calc.cell_output and "an absolute temperature, positive" in calc.cell_output


def test_a_quality_is_between_0_and_1():
    kilojoule.setup("thermo", quiet=True)
    namespace = _namespace()
    calc = _calc("x_2 + 1 == 3\n", namespace)
    assert "x_2" not in namespace
    assert "outside the bounds" in calc.cell_output and "a quality, between 0 and 1" in calc.cell_output


def test_no_real_solution():
    namespace = _namespace()
    calc = _calc("a**2 == -4\n", namespace)
    assert "a" not in namespace and "**Not solved:**" in calc.cell_output


def test_a_numeric_solution_needs_no_closed_form():
    namespace = _namespace(exp=__import__("numpy").exp)
    _calc("exp(r) == 2*r + 3\n", namespace)
    assert namespace["r"] == pytest.approx(1.92394, rel=1e-5)


def test_sides_with_different_units_are_named():
    namespace = _namespace()
    calc = _calc("a = Unknown('m')\na + Quantity(1, 'm') == Quantity(3, 's')\n", namespace)
    assert "a" not in namespace
    assert "**Not used by the solver:** line 3: its sides' units don't match" in calc.cell_output


# ---------------------------------------------------------------- more equations than unknowns


def test_an_extra_equation_is_checked():
    namespace = _namespace()
    calc = _calc("a + b == 10\na - b == 2\na*b == 24\n", namespace)
    assert namespace["a"] == pytest.approx(6)
    assert "\\checkmark" in calc.cell_output


def test_a_conflicting_equation_shows():
    namespace = _namespace()
    calc = _calc("a + b == 10\na - b == 2\na*b == 25\n", namespace)
    assert "\\neq" in calc.cell_output


def test_equations_that_disagree_solve_nothing():
    # entered with the solver off, then solved together: c is determined twice
    namespace = _namespace()
    _calc("c == 3\nc + 1 == 5\n", namespace, solve=False)
    registry = unknowns.registry(namespace)
    blocks = solver.solve(registry, namespace)
    assert "c" not in namespace
    assert any(b.note and "disagree" in b.note for b in blocks)


def test_equations_that_agree_solve():
    namespace = _namespace()
    _calc("c == 3\nc + 1 == 4\n", namespace, solve=False)
    registry = unknowns.registry(namespace)
    blocks = solver.solve(registry, namespace)
    assert namespace["c"] == pytest.approx(3)
    assert [len(b.checks) for b in blocks if b.solved] == [1]


# ---------------------------------------------------------------- re-running


def test_re_running_gives_the_same_output():
    namespace = _heating()
    first = _calc(REASSIGNED, namespace).cell_output
    second = _calc(REASSIGNED, namespace).cell_output
    assert first == second
    assert "removed" not in second


def test_re_running_clears_what_the_cell_solved_first():
    namespace = _heating()
    _calc(REASSIGNED, namespace)
    edited = REASSIGNED.replace("100", "50")
    _calc(edited, namespace)
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)


def test_another_cells_equations_are_used():
    namespace = _heating()
    _calc("q = c_p*(T_2 - T_1)\n", namespace)
    assert "T_2" not in namespace
    calc = _calc("q == Quantity(50, 'kJ/kg')\n", namespace)
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)
    assert "**Solved** line 2 of another cell for $T_{2}$" in calc.cell_output


def test_re_running_a_cell_clears_values_another_cell_solved_with_it():
    namespace = _heating()
    first = _calc("q = c_p*(T_2 - T_1)\n", namespace).cell_output
    _calc("q == Quantity(50, 'kJ/kg')\n", namespace)
    again = _calc("q = c_p*(T_2 - T_1)\n", namespace).cell_output
    assert "T_2" not in namespace and "q" not in namespace
    # as on its first run, with a note to run the other cell again
    assert again.startswith(first.rstrip())
    assert "**Solved values cleared**" in again and "run it again" in again
    # which solves again
    _calc("q == Quantity(50, 'kJ/kg')\n", namespace)
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)


def test_setup_takes_solved_values_away():
    namespace = _heating()
    _calc(REASSIGNED, namespace)
    unknowns.reset()
    assert "T_2" not in namespace and "q" not in namespace


def test_a_cell_is_recognized_by_its_id_or_its_statements():
    edited = solver.CellRef("abc", 3, frozenset({"x = 2"}))
    assert edited.same(solver.CellRef("abc", 1, frozenset({"x = 1"})), "x = 1")
    assert not edited.same(solver.CellRef("xyz", 1, frozenset({"x = 2"})), "x = 2")
    no_id = solver.CellRef(None, None, frozenset({"x = 2", "y = 3"}))
    assert no_id.same(solver.CellRef(None, 1, frozenset({"x = 2"})), "x = 2")
    assert not no_id.same(solver.CellRef(None, 1, frozenset({"z = 2"})), "z = 2")


# ---------------------------------------------------------------- the report


def test_a_labeled_equation_is_named_by_its_number():
    namespace = _heating()
    calc = _calc("h = c_p*(T_2 - T_1)   #[eq:heating]\nh = Quantity(100, 'kJ/kg')\n", namespace)
    assert "**Solved** (1) and line 3 for $T_{2}$" in calc.cell_output


def test_references():
    here = solver.CellRef(None, 5, frozenset({"a == 1"}))
    other = solver.CellRef(None, 2, frozenset({"b == 1"}))
    rels = [
        solver.Relation(None, None, (), {}, line=3, statement="a == 1", cell=here),
        solver.Relation(None, None, (), {}, line=7, statement="a == 1", cell=here, label=2),
        solver.Relation(None, None, (), {}, line=4, statement="a == 1", cell=here),
        solver.Relation(None, None, (), {}, line=2, statement="b == 1", cell=other),
    ]
    assert solver.references(rels, here) == "(2), lines 3 and 4 and line 2 of cell [2]"


def test_an_element_of_an_undefined_name_gets_a_column():
    kilojoule.setup("thermo", quiet=True)
    states = kilojoule.states
    namespace = _namespace(states=states, T=states.dict["T"])
    source = ("T[1] = Quantity(300, 'K')\ncp[3] = Unknown('kJ/kg/K')\nq_x = cp[3]*(T[2] - T[1])\n"
              "T[2] = Quantity(310, 'K')\nq_x == Quantity(41.8, 'kJ/kg')\n")
    first = _calc(source, namespace).cell_output
    assert namespace["cp"]["3"].to("kJ/kg/K").magnitude == pytest.approx(4.18)
    assert "**New columns**" in first
    # the column goes with the value, and comes back with it
    assert _calc(source, namespace).cell_output == first


def test_an_editor_cell_id_recognizes_an_edited_cell():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    from kilojoule.magics import ShowCalcMagics

    shell = InteractiveShell.instance()
    shell.register_magics(ShowCalcMagics)

    def run(code, cell_id):
        with capture_output():
            shell.run_cell(code, store_history=True, cell_id=cell_id).raise_error()

    try:
        run("import kilojoule as kj\nfrom kilojoule.units import Quantity\n"
            "T_1 = Quantity(300, 'K')\nc_p = Quantity(1.005, 'kJ/kg/K')", "setup")
        run("%%showcalc --solve\nq = c_p*(T_2 - T_1)\nq == Quantity(50, 'kJ/kg')", "a")
        namespace = shell.user_ns
        assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)
        # the same cell, every line edited: only its ID says it's the same
        run("%%showcalc --solve\nq_2 = c_p*(T_3 - T_1)\nq_2 == Quantity(10, 'kJ/kg')", "a")
        assert "T_2" not in namespace and "q" not in namespace
        assert namespace["T_3"].to("K").magnitude == pytest.approx(300 + 10 / 1.005)
    finally:
        unknowns.reset()
        InteractiveShell.clear_instance()


# ---------------------------------------------------------------- earlier lines drawn again (D96)


def _before_report(output):
    return output.split("**Solved**")[0]


def test_an_earlier_line_is_drawn_again_as_a_full_calculation():
    namespace = _heating()
    output = _calc(REASSIGNED, namespace).cell_output
    first = _before_report(output)
    # line 2 now has T_2's value substituted and h's result, T_2 in the solved style
    assert "399.5\\ \\mathrm{K} - 300\\ \\mathrm{K}" in first
    assert styles.apply("solved", "T_{2}") in first
    assert UNKNOWN not in first
    # line 3 too, and the report still says what was solved from where
    assert "200\\ \\frac{\\mathrm{kJ}}{\\mathrm{kg}}" in first
    assert "**Solved** lines 2 and 4 for $T_{2}$" in output


def test_drawing_again_keeps_where_solved_values_came_from():
    namespace = _heating()
    _calc(REASSIGNED, namespace)
    registry = unknowns.registry(namespace)
    assert all(solved.value is namespace[name] for name, solved in registry.solved.items())
    assert registry.given["h"].given is namespace["h"]


def test_an_equation_is_drawn_again_checked():
    namespace = _namespace()
    output = _calc("a + b == 10\na - b == 2\n", namespace).cell_output
    assert _before_report(output).count("\\checkmark") == 2


def test_a_labeled_line_keeps_its_number():
    namespace = _heating()
    output = _calc("h = c_p*(T_2 - T_1)   #[eq:heating]\nh = Quantity(100, 'kJ/kg')\n", namespace).cell_output
    first = _before_report(output)
    assert "\\tag{1}" in first and "399.5" in first


def test_a_line_whose_unknowns_stay_unknown_is_left_as_it_was():
    namespace = _heating()
    output = _calc("h = c_p*(T_2 - T_1)\nz = w*2\nh = Quantity(100, 'kJ/kg')\n", namespace).cell_output
    assert UNKNOWN + "z}}" in output and UNKNOWN + "w}}" in output


def test_a_table_entry_line_is_drawn_again_and_keeps_its_solved_value():
    kilojoule.setup("thermo", units="kSI", T="degC", quiet=True)
    states = kilojoule.states
    namespace = _namespace(states=states, c_p=Quantity(1.005, "kJ/kg/K"), T=states.dict["T"],
                           h=states.dict["h"])
    source = "T[1] = Quantity(25, 'degC')\nh[2] = c_p*(T[2] - T[1])\nh[2] == Quantity(50, 'kJ/kg')\n"
    output = _calc(source, namespace).cell_output
    assert UNKNOWN not in _before_report(output)
    registry = unknowns.registry(namespace)
    assert registry.solved["T[2]"].value is states.dict["T"].dict["2"]


def test_with_the_solver_off_nothing_is_drawn_again():
    namespace = _heating()
    output = _calc(REASSIGNED, namespace, solve=False).cell_output
    assert UNKNOWN + "T_{2}}}}" in output and "\\x00" not in output


def test_the_rubric_gets_the_full_calculation(monkeypatch):
    import kilojoule.display as kd

    shown = []
    monkeypatch.setattr(kd, "display", lambda obj, **kw: shown.append((obj, kw)))
    namespace = _heating()
    _calc("h = c_p*(T_2 - T_1)  #[2] Heating\nh = Quantity(100, 'kJ/kg')\n", namespace)
    rubric = shown[-1][1]["metadata"]["kilojoule"]["rubric"]
    text = str(rubric)
    assert "399.5" in text and "red" not in text
