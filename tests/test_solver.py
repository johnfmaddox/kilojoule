"""Tests for the solver: a %%kilojoule cell's
equations with unknowns, solved after each statement, symbolically or
numerically; solved values written to the namespace or the table,
tagged with where they came from, and cleared when a cell whose
equations gave them runs again, in any cell."""

import pytest

import kilojoule
from kilojoule import Unknown, params, styles
from kilojoule._params import ParameterError
from kilojoule._showcalc import solver, unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits", "every_line_numbered")

UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "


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


@pytest.mark.usefixtures("no_plus_minus")
def test_reassigning_an_unknown_solves_with_both_lines():
    params["solver.solved_lines"] = "in place"
    # line 2 and line 4 together give T_2; line 3 then gives q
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


@pytest.mark.parametrize("guess", [3.0, 4.9])
def test_the_end_of_a_propertys_data_is_no_solution(guess):
    """A search that can go no further because the data end there hasn't
    solved the equations. These meet at 5.53 and at -5.43"""
    def limited(x):
        if abs(x) > 5:
            raise ValueError("the data go to 5")
        return x**2

    namespace = _namespace(limited=limited, x=Unknown(guess=guess), y=Unknown(guess=guess**2))
    output = _calc("y = limited(x)\ny = 30 + x/10\n", namespace).cell_output
    assert "**Not solved:**" in output and "the data go to 5" in output
    assert not {"x", "y"} & set(unknowns.registry(namespace).solved)
    # where they meet within the data, they're solved
    namespace = _namespace(limited=limited, x=Unknown(guess=guess), y=Unknown(guess=guess**2))
    _calc("y = limited(x)\ny = 24 + x/10\n", namespace)
    assert float(namespace["x"]) == pytest.approx(4.94923, rel=1e-5)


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


@pytest.mark.parametrize("method", ["symbolic", "numeric"])
@pytest.mark.parametrize("bounds, root", [("(None, 0)", -2), ("(None, -1)", -2), ("(-10, 0)", -2), ("(0, None)", 2)])
def test_declared_bounds_replace_a_lengths_default_ones(method, bounds, root):
    # a length is positive unless its declaration says otherwise: None is
    # no bound on that side, not the default one
    namespace = _namespace()
    params["solver.method"] = method
    _calc(f"L = Unknown('m', bounds={bounds})\nL**2 == Quantity(4, 'm^2')\n", namespace)
    assert namespace["L"].to("m").magnitude == pytest.approx(root)


def test_a_length_with_no_declared_bounds_is_positive():
    namespace = _namespace()
    _calc("L = Unknown('m', guess=-3)\nL**2 == Quantity(4, 'm^2')\n", namespace)
    assert namespace["L"].to("m").magnitude == pytest.approx(2)


# ---------------------------------------------------------------- the report


def test_a_labeled_equation_is_named_by_its_number():
    namespace = _heating()
    calc = _calc("h = c_p*(T_2 - T_1)   #[eq:heating]\nh = Quantity(100, 'kJ/kg')\n", namespace)
    reference = "<!--kilojoule-eqref{eq:heating}-->(1)<!--/kilojoule-eqref-->"
    assert f"**Solved** {reference} and line 3 for $T_{{2}}$" in calc.cell_output


def test_the_report_names_a_hidden_equation_by_its_line():
    namespace = _heating(T_2=Unknown("K"))
    calc = _calc("h = c_p*(T_2 - T_1)   #[eq:heating hide]\nh = Quantity(100, 'kJ/kg')\n", namespace)
    assert "**Solved** lines 2 and 3 for $T_{2}$" in calc.cell_output and "kilojoule-" not in calc.cell_output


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

    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)

    def run(code, cell_id):
        with capture_output():
            shell.run_cell(code, store_history=True, cell_id=cell_id).raise_error()

    try:
        run("import kilojoule as kj\nfrom kilojoule.units import Quantity\n"
            "T_1 = Quantity(300, 'K')\nc_p = Quantity(1.005, 'kJ/kg/K')", "setup")
        run("%%kilojoule --solve\nq = c_p*(T_2 - T_1)\nq == Quantity(50, 'kJ/kg')", "a")
        namespace = shell.user_ns
        assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)
        # the same cell, every line edited: only its ID says it's the same
        run("%%kilojoule --solve\nq_2 = c_p*(T_3 - T_1)\nq_2 == Quantity(10, 'kJ/kg')", "a")
        assert "T_2" not in namespace and "q" not in namespace
        assert namespace["T_3"].to("K").magnitude == pytest.approx(300 + 10 / 1.005)
    finally:
        unknowns.reset()
        InteractiveShell.clear_instance()


def test_another_cell_is_named_by_its_execution_count():
    params["solver.solved_lines"] = "in place"
    # IPython 9 counts on to the next cell while one runs: the running
    # cell's In [n] is its result's
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    from kilojoule.magics import KilojouleMagics

    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    try:
        with capture_output() as captured:
            for code, cell_id in (
                    ("from kilojoule.units import Quantity\nT_1 = Quantity(300, 'K')\n"
                     "c_p = Quantity(1.005, 'kJ/kg/K')", "setup"),
                    ("%%kilojoule --solve\nq = c_p*(T_2 - T_1)", "a"),
                    ("%%kilojoule --solve\nq == Quantity(50, 'kJ/kg')", "b")):
                shell.run_cell(code, store_history=True, cell_id=cell_id).raise_error()
        text = "".join(output.data.get("text/markdown", "") for output in captured.outputs)
        assert "**Solved** line 2 of cell [2] for $T_{2}$" in text
        assert "**Drawn again** with values solved in cell [3]: line 2" in text
    finally:
        unknowns.reset()
        InteractiveShell.clear_instance()


# ---------------------------------------------------------------- earlier lines drawn again


def _before_report(output):
    return output.split("**Solved**")[0]


def test_an_earlier_line_is_drawn_again_as_a_full_calculation():
    params["solver.solved_lines"] = "in place"
    namespace = _heating()
    output = _calc(REASSIGNED, namespace).cell_output
    first = _before_report(output)
    # line 2 now has T_2's value substituted and h's result, T_2 in the solved style
    assert "399.502\\ \\mathrm{K} - 300\\ \\mathrm{K}" in first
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
    params["solver.solved_lines"] = "in place"
    namespace = _namespace()
    output = _calc("a + b == 10\na - b == 2\n", namespace).cell_output
    assert _before_report(output).count("\\checkmark") == 2


def test_a_labeled_line_keeps_its_number():
    params["solver.solved_lines"] = "in place"
    namespace = _heating()
    output = _calc("h = c_p*(T_2 - T_1)   #[eq:heating]\nh = Quantity(100, 'kJ/kg')\n", namespace).cell_output
    first = _before_report(output)
    assert "\\tag{1}" in first and "399.5" in first


def test_a_line_whose_unknowns_stay_unknown_is_left_as_it_was():
    namespace = _heating()
    output = _calc("h = c_p*(T_2 - T_1)\nz = w*2\nh = Quantity(100, 'kJ/kg')\n", namespace).cell_output
    assert UNKNOWN + "z}}}" in output and UNKNOWN + "w}}}" in output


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


# ---------------------------------------------------------------- earlier cells updated in place


@pytest.fixture
def shown(monkeypatch):
    """What the cells display and update: ``(kind, display_id, markdown,
    keywords)``"""
    import kilojoule.display as kd

    found = []
    monkeypatch.setattr(kd, "display", lambda obj, **kw: found.append(
        ("display", kw.pop("display_id", None), obj.data, kw)))
    monkeypatch.setattr(kd, "update_display", lambda obj, **kw: found.append(
        ("update", kw.pop("display_id", None), obj.data, kw)))
    return found


EARLIER = "q = c_p*(T_2 - T_1)\n"
LATER = "q == Quantity(50, 'kJ/kg')\n"


def _updates(shown, calc):
    return [markdown for kind, key, markdown, _ in shown if kind == "update" and key == calc._display_id]


def test_a_later_cells_solve_draws_an_earlier_cells_line_again(shown):
    params["solver.solved_lines"] = "in place"
    namespace = _heating()
    earlier = _calc(EARLIER, namespace)
    kind, key, first, _ = shown[0]
    assert kind == "display" and key == earlier._display_id and UNKNOWN in first
    later = _calc(LATER, namespace)
    (updated,) = _updates(shown, earlier)
    # the full calculation, where the line was, and nothing left unknown
    assert "349.751\\ \\mathrm{K} - 300\\ \\mathrm{K}" in updated
    assert styles.apply("solved", "T_{2}") in updated
    assert UNKNOWN not in updated and "**Unknowns**" not in updated
    assert "**Drawn again** with values solved in another cell: line 2" in updated
    assert earlier.cell_output == updated
    # the later cell says what it solved
    assert "**Solved** line 2 of another cell for $T_{2}$" in later.cell_output


def test_an_earlier_line_is_drawn_with_the_values_it_read(shown):
    params["solver.solved_lines"] = "in place"
    # a later line gives c_p another value: the earlier line, and the
    # solve, still use the one it read
    namespace = _heating()
    earlier = _calc(EARLIER, namespace)
    _calc("c_p = Quantity(4.18, 'kJ/kg/K')\n" + LATER, namespace)
    (updated,) = _updates(shown, earlier)
    assert "1.005" in updated and "4.18" not in updated
    assert namespace["c_p"].magnitude == pytest.approx(4.18)


def test_an_earlier_line_shows_its_unknowns_again_when_the_values_are_cleared(shown):
    params["solver.solved_lines"] = "in place"
    namespace = _heating()
    earlier = _calc(EARLIER, namespace)
    first = earlier.cell_output
    _calc(LATER, namespace)
    # the later cell runs again: the values it solved with the earlier
    # cell's equation are cleared, until that cell runs again
    _calc(LATER, namespace)
    restored = _updates(shown, earlier)[-1]
    assert "T_2" not in namespace
    # the line as first shown; its list of unknowns less q, which the
    # later cell's own equation solves
    assert restored.split("**Unknowns**")[0] == first.split("**Unknowns**")[0]
    assert "T_{2}}}}$ isn't defined" in restored and "depends on" not in restored


def test_a_later_cells_line_is_drawn_again_when_an_earlier_cell_re_solves(shown):
    params["solver.solved_lines"] = "in place"
    namespace = _heating()
    _calc(EARLIER, namespace)
    _calc(LATER, namespace)
    later = _calc(LATER, namespace)
    # the earlier cell runs again and solves q anew with the later cell's equation
    shown.clear()
    _calc(EARLIER, namespace)
    assert _updates(shown, later)
    assert "\\checkmark" in later.cell_output


@pytest.mark.parametrize("earlier, later", [
    ("y = Unknown('kJ/kg')\n", "y == Quantity(50, 'kJ/kg')\n"),  # its units declared
    ("y = c_p*(T_2 - T_1)\n", "y == Quantity(50, 'kJ/kg')\n"),  # from its equation
    ("y = Unknown('kJ/kg', guess=-3)\n", "y**2 == Quantity(4, 'kJ^2/kg^2')\n"),  # its guess picks the root
    ("y = Unknown('kJ/kg', bounds=(None, 0))\n", "y**2 == Quantity(4, 'kJ^2/kg^2')\n"),
])
def test_a_cell_run_again_keeps_what_an_earlier_cell_said_of_its_unknown(earlier, later):
    namespace = _heating()
    _calc(earlier, namespace)
    _calc(later, namespace)
    first = namespace["y"]
    assert first.to("kJ/kg").magnitude == pytest.approx(-2 if "**" in later else 50)
    for _ in range(2):
        output = _calc(later, namespace).cell_output
        assert "Not used by the solver" not in output
        assert namespace["y"].units == first.units
        assert namespace["y"].magnitude == pytest.approx(first.magnitude)


def test_a_later_cell_runs_again_after_a_heat_transfer_setup():
    # q has no units of its own in this preset: they come from the earlier cell
    try:
        kilojoule.setup("heat transfer", quiet=True)
        namespace = _heating()
        _calc(EARLIER, namespace)
        for _ in range(2):
            _calc(LATER, namespace)
            assert namespace["q"].to("kJ/kg").magnitude == pytest.approx(50)
        _calc(EARLIER, namespace)
        assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)
    finally:
        kilojoule.setup("thermo", T="K", quiet=True)


def test_an_edited_cell_starts_its_own_unknowns_over(monkeypatch):
    # y was this cell's own: its old units don't hold it back
    import ast

    monkeypatch.setattr(solver, "current_cell", lambda tree: solver.CellRef(
        "a", 1, frozenset(ast.unparse(node) for node in tree.body)))
    namespace = _heating()
    _calc("y = Unknown('m')\ny == Quantity(4, 'm')\n", namespace)
    assert namespace["y"].to("m").magnitude == pytest.approx(4)
    _calc("y == 5\n", namespace)
    assert float(namespace["y"]) == pytest.approx(5)


DECLARED = "T = Unknown('K')\nQ = C*T\nQ = Q_max - b*T\n"


@pytest.fixture
def cells(monkeypatch):
    """Runs cells told apart by their IDs, as an editor sends them: ``run("a", source)``"""
    import ast

    namespace = _namespace(C=Quantity(2, "kJ/K"), b=Quantity(1, "kJ/K"), Q_max=Quantity(900, "kJ"))
    runs = []

    def run(key, source, **kwargs):
        runs.append(key)
        monkeypatch.setattr(solver, "current_cell", lambda tree: solver.CellRef(
            key, len(runs), frozenset(ast.unparse(node) for node in tree.body)))
        return _calc(source, namespace, **kwargs).cell_output

    run.namespace = namespace
    return run


def test_the_report_names_the_equations_a_new_declaration_sets_aside(cells):
    assert "Set aside" not in cells("a", DECLARED)
    cells.namespace["Q_max"] = Quantity(600, "kJ")
    output = cells("b", DECLARED)
    assert "**Set aside:** lines 3 and 4 of cell [1] are not used any more, because $T$ is declared again." in output
    assert cells.namespace["T"].to("K").magnitude == pytest.approx(200)


def test_running_a_cell_again_sets_nothing_aside(cells):
    cells("a", DECLARED)
    assert "Set aside" not in cells("a", DECLARED)


def test_an_unknown_declared_again_in_an_ordinary_cell_sets_its_equations_aside(cells):
    cells("a", DECLARED)
    cells.namespace["T"] = Unknown("K")
    output = cells("b", "T == Quantity(4, 'K')\n")
    assert "lines 3 and 4 of cell [1] are not used any more, because $T$ is declared again." in output
    assert cells.namespace["T"].to("K").magnitude == pytest.approx(4)


def test_an_equation_with_another_unknown_left_is_not_set_aside(cells):
    cells("a", "T = Unknown('K')\nQ = C*T\n")
    assert "Set aside" not in cells("b", "T = Unknown('K')\nT == Quantity(4, 'K')\n")
    assert cells.namespace["Q"].to("kJ").magnitude == pytest.approx(8)


def test_a_copied_optimization_names_the_limits_it_does_not_use(cells):
    import kilojoule as kj

    cells.namespace["kj"] = kj
    design = "D = kj.Design('m', bounds=(1, 3))\nA = D**2\n"
    cells("a", design + "D <= Quantity(2, 'm')\nkj.maximize(A)\n", solve=None)
    assert cells.namespace["D"].to("m").magnitude == pytest.approx(2)
    output = cells("b", design + "kj.maximize(A)\n", solve=None)
    assert cells.namespace["D"].to("m").magnitude == pytest.approx(3)
    assert "**Set aside:** lines 3 and 4 of cell [1] are not used any more, because $D$ is declared again." in output


def test_with_the_solver_off_a_new_declaration_says_nothing(cells):
    source = "T = Unknown('K')\nT == Quantity(3, 'K')\n"
    cells("a", source, solve=False)
    assert "Set aside" not in cells("b", source, solve=False)


def test_the_cleared_note_goes_once_the_value_is_solved_again(shown):
    namespace = _heating()
    earlier = _calc(EARLIER, namespace)
    _calc(LATER, namespace)
    earlier = _calc(EARLIER, namespace)
    assert "**Solved values cleared**" in earlier.cell_output
    _calc(LATER, namespace)
    updated = _updates(shown, earlier)[-1]
    assert "**Solved values cleared**" not in updated
    assert styles.apply("solved", "T_{2}") in updated


def test_the_updated_output_keeps_its_rubric(shown):
    namespace = _heating()
    earlier = _calc("q = c_p*(T_2 - T_1)  #[2] Heating\n", namespace)
    _calc(LATER, namespace)
    kind, key, markdown, keywords = shown[-1]
    assert kind == "update" and key == earlier._display_id
    rubric = str(keywords["metadata"]["kilojoule"]["rubric"])
    assert "349.75" in rubric and "red" not in rubric


def test_only_cells_with_lines_to_draw_again_get_a_display_id(shown):
    namespace = _heating()
    _calc("a = 2\n", namespace)
    _calc(EARLIER, namespace, solve=False)
    assert [key for _, key, _, _ in shown] == [None, None]
    assert not unknowns.registry(namespace).outputs


def test_a_cell_run_again_replaces_its_kept_output(shown):
    namespace = _heating()
    _calc(EARLIER, namespace)
    again = _calc(EARLIER, namespace)
    assert unknowns.registry(namespace).outputs == [again]


# ---------------------------------------------------------------- a method per group, and the time limit


def test_a_marker_chooses_the_method_for_its_equations():
    namespace = _heating()
    output = _calc("h = c_p*(T_2 - T_1)   #[solve=numeric]\nh = Quantity(100, 'kJ/kg')\n",
                   namespace).cell_output
    assert "**Solved** lines 2 and 3 for $T_{2}$, numerically" in output
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 100 / 1.005)


def test_a_marker_wins_over_the_cells_method():
    namespace = _heating()
    output = _calc("h = c_p*(T_2 - T_1)   #[solve=auto]\nh = Quantity(100, 'kJ/kg')\n",
                   namespace, solve="numeric").cell_output
    assert "for $T_{2}$, symbolically" in output


def test_a_marker_applies_only_to_its_own_group():
    namespace = _heating()
    source = ("h = c_p*(T_2 - T_1)   #[solve=numeric]\nh = Quantity(100, 'kJ/kg')\n"
              "q = c_p*(T_3 - T_1)\nq = Quantity(50, 'kJ/kg')\n")
    output = _calc(source, namespace).cell_output
    assert "for $T_{2}$, numerically" in output and "for $T_{3}$, symbolically" in output


def test_equations_asking_for_different_methods_are_not_solved():
    namespace = _namespace()
    output = _calc("a*b == 6   #[solve=numeric]\na + b == 5   #[solve=symbolic]\n", namespace).cell_output
    assert ("**Not solved:** lines 2 and 3 for $a$, $b$: its equations ask for different methods: "
            "`solve=numeric` on line 2 and `solve=symbolic` on line 3.") in output
    assert "a" not in namespace


def test_another_cells_marker_counts():
    namespace = _heating()
    _calc("q = c_p*(T_2 - T_1)   #[solve=numeric]\n", namespace)
    output = _calc("q == Quantity(50, 'kJ/kg')\n", namespace).cell_output
    assert "for $T_{2}$, numerically" in output


def test_a_marker_on_a_line_without_an_equation_warns(caplog):
    with caplog.at_level("WARNING", logger="kilojoule.display"):
        _calc("x2 = c_p*T_1   #[solve=numeric]\n", _heating())
    assert "line 2: `solve=numeric` applies to no equation the solver uses" in caplog.text


def test_the_solve_marker_grammar():
    from kilojoule._markers import marker_problem, parse_marker
    from kilojoule._showcalc import parse_cell

    assert parse_marker("[solve=numeric]").solve == "numeric"
    assert parse_marker("[3 solve=Symbolic box]").solve == "symbolic"
    assert "auto, symbolic or numeric" in marker_problem("[solve=newton]")
    assert "repeats `solve=`" in marker_problem("[solve=auto solve=numeric]")
    cell = parse_cell("#= a = b  #[solve=numeric]\n")
    assert any("not a `#=` line" in message for _, message in cell.marker_problems)


def test_the_time_limit_setting_limits_the_symbolic_attempt(monkeypatch):
    import time

    import sympy

    solve = sympy.solve

    def slow(*args, **kwargs):
        time.sleep(0.3)
        return solve(*args, **kwargs)

    monkeypatch.setattr(sympy, "solve", slow)
    params["solver.time_limit"] = 0.05
    namespace = _heating()
    output = _calc(REASSIGNED, namespace, solve="symbolic").cell_output
    assert "no symbolic solution within 0.05 s" in output
    assert "T_2" not in namespace
    # auto goes on to solve it numerically
    output = _calc(REASSIGNED, _heating(), solve="auto").cell_output
    assert "for $T_{2}$, numerically" in output


def test_without_threads_the_solver_works_with_no_time_limit(monkeypatch):
    # as in a browser's Python (Pyodide), where no thread can be started
    import threading

    def refused(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refused)
    params["solver.time_limit"] = 1e-9
    namespace = _heating()
    output = _calc(REASSIGNED, namespace, solve="symbolic").cell_output
    assert "for $T_{2}$, symbolically" in output
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 100/1.005)


def test_a_find_answer_the_solver_finds_records_its_value(monkeypatch):
    # x is unknown when its line runs; the solve that
    # follows gives it, and the find entry records the solved value
    from kilojoule import display

    shown = []
    monkeypatch.setattr(display, "display", lambda *args, **kwargs: shown.append(kwargs))
    monkeypatch.setattr(display, "update_display", lambda *args, **kwargs: shown.append(kwargs))
    namespace = _namespace()
    _calc("x = Unknown('m')  #[find]\n"
          "2*x == Quantity(3, 'm')\n", namespace)
    saved = [s["metadata"]["kilojoule"] for s in shown if s.get("metadata")][-1]
    [found] = saved["find"]
    assert found["value"] == {"base": 1.5, "base_units": "m", "units": "m"}


# ----------------------- solved lines after the report

IN_REPORT = {"solved_lines": "in report"}
FULL = "399.502\\ \\mathrm{K} - 300\\ \\mathrm{K}"  # line 2 drawn with its values
T_2_WRITTEN = ("T_{2} &= \\frac{h}{c_{p}} + T_{1} \\\\\n"
               "    &= \\frac{100\\ \\frac{\\mathrm{kJ}}{\\mathrm{kg}}}{1.005\\ \\frac{\\mathrm{kJ}}"
               "{\\left(\\mathrm{K} \\cdot \\mathrm{kg}\\right)}} + 300\\ \\mathrm{K} \\\\\n"
               "    &= 399.502\\ \\mathrm{K}")


def test_solutions_go_in_the_report_by_default():
    assert params["solver.solved_lines"] == "in report"
    assert _calc(REASSIGNED, _heating()).cell_output == _calc(REASSIGNED, _heating(), **IN_REPORT).cell_output


@pytest.mark.usefixtures("no_plus_minus")
def test_in_place_a_solved_line_is_drawn_again_where_it_was():
    output = _calc(REASSIGNED, _heating(), solved_lines="in place").cell_output
    # the line with T_2, drawn again where it was, before the report, which gives the value alone
    before, _, after = output.partition("**Solved**")
    assert FULL in before and UNKNOWN not in output
    assert FULL not in after and "T_{2} &= 399.502\\ \\mathrm{K}" in after and "\\frac{h}{c_{p}}" not in output


def test_in_the_report_a_solved_line_keeps_its_symbolic_form_and_loses_its_marks():
    # in its place the equation as it was written, its names no longer marked as unknowns
    output = _calc(REASSIGNED, _heating(), **IN_REPORT).cell_output
    first = output.partition("**Solved**")[0]
    assert "  h &=   c_{p}  \\cdot  \\left(  T_{2} - T_{1}  \\right)  \n\\end{align}" in first
    assert "  q &=   h  \\cdot  2  \n\\end{align}" in first
    assert UNKNOWN not in output and "399.5" not in first and "**Unknowns**" not in output


@pytest.mark.usefixtures("no_plus_minus")
def test_in_the_report_a_symbolic_solution_is_written_out():
    # the unknown alone, as an expression of the names, then with their values, then its value
    namespace = _heating()
    output = _calc(REASSIGNED, namespace, **IN_REPORT).cell_output
    assert "**Solved** lines 2 and 4 for $T_{2}$, symbolically:\n\n\\begin{align}\n  " + T_2_WRITTEN in output
    assert ("**Solved** lines 3 and 4 for $q$, symbolically:\n\n\\begin{align}\n  q &= 2 \\cdot h \\\\\n"
            "    &= 2 \\cdot 100\\ \\frac{\\mathrm{kJ}}{\\mathrm{kg}} \\\\\n"
            "    &= 200.0\\ \\frac{\\mathrm{kJ}}{\\mathrm{kg}}") in output
    # the equations aren't drawn again with their values
    assert FULL not in output
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 100 / 1.005)


def test_in_the_report_found_values_are_marked_when_thats_asked_for():
    params["styles.mark_resolved"] = True
    output = _calc(REASSIGNED, _heating(), **IN_REPORT).cell_output
    solved = styles.apply("solved", "T_{2}")
    assert solved == r"{\underset{\checkmark}{T_{2}}}"
    # in its place, the solved name has the mark of a value found; h, which line 4 gave, has none
    assert "  h &=   c_{p}  \\cdot  \\left(  " + solved + " - T_{1}  \\right)" in output
    assert "  " + solved + " &= \\frac{h}{c_{p}} + T_{1}" in output
    assert UNKNOWN not in output


def test_the_setting_chooses_where_solved_lines_go():
    params["solver.solved_lines"] = "in place"
    assert FULL in _calc(REASSIGNED, _heating()).cell_output.partition("**Solved**")[0]
    unknowns.reset()
    # the cell's own argument wins
    assert FULL not in _calc(REASSIGNED, _heating(), solved_lines="in report").cell_output
    with pytest.raises(ParameterError, match="Did you mean 'in report'"):
        params["solver.solved_lines"] = "in reprt"
    with pytest.raises(TypeError, match="solved_lines must be one of 'in report', 'in place'"):
        _calc("a = 1\n", _heating(), solved_lines="after")


@pytest.mark.usefixtures("no_plus_minus")
def test_in_the_report_equations_solved_numerically_are_drawn_with_their_values():
    # no expression to write: the value, then the equations with the values put in
    output = _calc("h = c_p*(T_2 - T_1)\nh = Quantity(100, 'kJ/kg')\n", _heating(), solve="numeric",
                   **IN_REPORT).cell_output
    first, _, report = output.partition("**Solved**")
    assert "  h &=   c_{p}  \\cdot  \\left(  T_{2} - T_{1}  \\right)  \n\\end{align}" in first and FULL not in first
    assert "numerically:\n\n\\begin{align}\n  T_{2} &= 399.502\\ \\mathrm{K}\n\\end{align}" in report
    assert report.index("T_{2} &= 399.5") < report.index(FULL)
    assert "\\frac{h}{c_{p}}" not in output


def test_in_the_report_a_group_too_large_to_write_out_is_drawn_with_its_values():
    # four unknowns: each one's expression would be too long to read, so the values, then the equations
    source = "j_1 + j_2 + j_3 + j_4 == 10\nj_1 - j_2 == -1\nj_3 - j_2 == 1\nj_4 - j_3 == 1\n"
    namespace = _namespace()
    output = _calc(source, namespace, **IN_REPORT).cell_output
    assert [float(namespace[f"j_{i}"]) for i in (1, 2, 3, 4)] == pytest.approx([1, 2, 3, 4])
    first, _, report = output.partition("**Solved**")
    assert "symbolically:" in report and "  j_{1} &=  1.0 " in report and "  j_{4} &=  4.0 " in report
    # in their places the equations as written, unmarked; in the report, each checked with the values
    assert "  j_{1} + j_{2} + j_{3} + j_{4} &= 10\n\\end{align}" in first and UNKNOWN not in output
    assert report.count("\\quad \\checkmark") == 4 and "\\checkmark" not in first


@pytest.mark.usefixtures("no_plus_minus")
def test_in_the_report_an_earlier_cells_line_loses_its_marks_too(shown):
    namespace = _heating()
    earlier = _calc(EARLIER, namespace, **IN_REPORT)
    assert UNKNOWN + "T_{2}}}}" in earlier.cell_output
    later = _calc(LATER, namespace, **IN_REPORT)
    (updated,) = _updates(shown, earlier)
    # the earlier cell: its line as written, unmarked, with no values, no list of unknowns and no note
    assert "  q &=   c_{p}  \\cdot  \\left(  T_{2} - T_{1}  \\right)  \n\\end{align}" in updated
    assert UNKNOWN not in updated and "349.75" not in updated
    assert "**Unknowns**" not in updated and "**Drawn again**" not in updated
    # the later cell: its own line unmarked too, and the solution written out in its report
    first, _, report = later.cell_output.partition("**Solved**")
    assert "  q &= 50\\ \\frac{\\mathrm{kJ}}{\\mathrm{kg}}\n\\end{align}" in first and UNKNOWN not in later.cell_output
    assert "line 2 of another cell for $T_{2}$, symbolically:\n\n\\begin{align}\n  T_{2} &= \\frac{q}{c_{p}} + T_{1}" in report
    assert "&= 349.751\\ \\mathrm{K}" in report and "349.751\\ \\mathrm{K} - 300" not in report
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 50 / 1.005)


def test_in_the_report_cleared_values_put_an_earlier_lines_marks_back(shown):
    namespace = _heating()
    earlier = _calc(EARLIER, namespace, **IN_REPORT)
    first = earlier.cell_output
    _calc(LATER, namespace, **IN_REPORT)
    # the later cell runs again: the values it solved with the earlier cell's equation are cleared
    again = _calc(LATER, namespace, **IN_REPORT)
    restored = _updates(shown, earlier)[-1]
    assert "T_2" not in namespace and "**Solved values cleared**" in again.cell_output
    # T_2 is an unknown again; q isn't, as the later cell still gives it a value
    marked = styles.apply("unknown", "q")
    assert restored.split("**Unknowns**")[0] == first.split("**Unknowns**")[0].replace(marked, "q")
    assert marked in first and UNKNOWN + "T_{2}}}}" in restored


@pytest.mark.parametrize("where", ["in report", "in place"])
def test_a_solved_value_given_again_later_keeps_an_earlier_line_solved(shown, where):
    params["solver.solved_lines"] = where
    namespace = _heating(Unknown=Unknown)
    source = "T_2 = Unknown('K')\nq = Quantity(50, 'kJ/kg')\nq == c_p*(T_2 - T_1)\n"
    solved = _calc(source, namespace)
    before = solved.cell_output
    # drawn in place, only the line that declares it has its mark
    assert before.count(UNKNOWN) == (1 if where == "in place" else 0)
    # a later cell shows the value in other units, and another gives it a new one: it's still not an unknown
    _calc("T_2 = T_2.to('degC')\n", namespace)
    _calc("T_2 = Quantity(350, 'K')\n", namespace)
    assert solved.cell_output == before and not _updates(shown, solved)
    # declared again, it is one, in the new cell; the earlier cell's equation was solved, and stays so
    assert UNKNOWN in _calc("T_2 = Unknown('K')\n", namespace).cell_output


def test_in_the_report_a_rubric_item_still_gets_the_solved_line():
    from kilojoule import _markers

    _calc("h = c_p*(T_2 - T_1)  #[3] Enthalpy change\nh = Quantity(100, 'kJ/kg')\n", _heating(), **IN_REPORT)
    (item,) = list(_markers.SESSION_RUNS.values())[-1][0]["items"]
    assert item["label"] == "Enthalpy change" and "399.5" in str(item)


def test_in_the_report_the_optimizers_lines_follow_its_report():
    from kilojoule import Design, maximize

    namespace = {"Quantity": Quantity, "Design": Design, "maximize": maximize}
    source = "r = Design(bounds=(0.5, 4))\ny = r*(3 - r)\nmaximize(y, method='numeric')\n"
    output = _calc(source, namespace, **IN_REPORT).cell_output
    first, _, report = output.partition("**Maximized**")
    # in its place: the line as written, unmarked now; the line that declares r keeps its mark
    assert "  y &=   r  \\cdot  \\left(  3 - r  \\right)  \n\\end{align}" in first and "1.5" not in first
    assert styles.apply("design", "r") + " &=  {??}" in first
    # after the report's optimum: the line with it
    assert report.index("r &= 1.5") < report.index("y &=   r  \\cdot  \\left(  3 - r  \\right)  \\\\")
    assert "&=   1.5   \\cdot  \\left(  3 -  1.5   \\right)" in report
    assert namespace["r"] == pytest.approx(1.5)


@pytest.mark.usefixtures("no_plus_minus")
def test_in_the_report_a_fault_in_writing_a_solution_out_leaves_the_values(monkeypatch):
    from kilojoule._showcalc import solution

    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(solution, "written", broken)
    namespace = _heating()
    output = _calc(REASSIGNED, namespace, **IN_REPORT).cell_output
    # as when it can't be written: the value, then the equation with the values
    report = output.partition("**Solved**")[2]
    assert "T_{2} &= 399.502\\ \\mathrm{K}" in report and FULL in report
    assert namespace["T_2"].to("K").magnitude == pytest.approx(300 + 100 / 1.005)


def test_in_the_report_only_what_is_still_to_find_keeps_its_mark():
    # T_2 is solved, x and y aren't: the line that has them all marks x and y alone
    output = _calc("h = c_p*(T_2 - T_1)\ny = x*(T_2 - T_1)\nh = Quantity(100, 'kJ/kg')\n", _heating()).cell_output
    x, y = styles.apply("unknown", "x"), styles.apply("unknown", "y")
    assert f"  {y} &=   {x}  \\cdot  \\left(  T_{{2}} - T_{{1}}  \\right)" in output
    # in the list of what's left too
    assert "**Unknowns**" in output and UNKNOWN + "T_{2}" not in output


def test_in_the_report_the_line_that_declares_a_solved_unknown_loses_its_mark(shown):
    namespace = _heating()
    earlier = _calc("T_2 = Unknown('K')\n", namespace)
    assert UNKNOWN + "T_{2}}}} &=" in earlier.cell_output
    _calc("Quantity(100, 'kJ/kg') == c_p*(T_2 - T_1)\n", namespace)
    (updated,) = _updates(shown, earlier)
    assert "  T_{2} &=" in updated and UNKNOWN not in updated


def test_in_the_report_a_table_entry_loses_its_mark():
    import kilojoule as kj
    from kilojoule import symbols

    kj.setup("thermo", quiet=True)
    try:
        namespace = _namespace(c_p=Quantity(1.005, "kJ/kg/K"), T=symbols.T)
        output = _calc("Quantity(100, 'kJ/kg') == c_p*(T[2] - Quantity(300, 'K'))\n", namespace).cell_output
        assert "**Solved**" in output and UNKNOWN not in output
    finally:
        kj.setup("thermo", quiet=True)


def test_kj_solve_writes_the_solution_after_the_equations_too():
    import kilojoule as kj

    c_p, T_1 = Quantity(1.005, "kJ/kg/K"), Quantity(300, "K")
    text = kj.solve("Quantity(100, 'kJ/kg') == c_p*(T_2 - T_1)")._repr_markdown_()
    first, _, report = text.partition("**Solved**")
    assert UNKNOWN not in text and "399.5" not in first and "+ T_{1}" in report and "\\checkmark" not in text
