"""Tests for unknowns in %%kilojoule: an undefined
name is an unknown, a line that uses one makes its target an unknown,
and the cell ends with a list of them. A table entry works the same
way, and the table isn't changed."""

import re

import pytest

import kilojoule
import kilojoule.display as display
from kilojoule import Unknown, params
from kilojoule._setup import configure_processes, configure_states
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity, ureg

# (tests/test_digit_style.py has the tests of the digits' colors)
pytestmark = pytest.mark.usefixtures("plain_digits")


@pytest.fixture(autouse=True)
def _fresh():
    """No unknowns, and kj.states and kj.processes as they were: a column
    a statement adds goes into kj.states itself. A test that runs
    setup() changes the tables' units and the settings in place: they're
    put back too, so later test files see a K states table."""
    unknowns.reset()
    tables = [kilojoule.states, kilojoule.processes]
    before = [(dict(t.dict), list(t._shown), set(t._removed)) for t in tables]
    yield
    unknowns.reset()
    params.reset(user_file=False)
    configure_states(kilojoule.states, "thermo", "kSI", "K")
    configure_processes(kilojoule.processes, "thermo", "kSI", "K")
    for table, (columns, shown, removed) in zip(tables, before):
        for name in set(table.dict) - set(columns):
            del table.dict[name]
        table._shown[:] = shown
        table._removed.clear()
        table._removed.update(removed)
        for column in table.dict.values():
            column.dict.clear()


def _calc(source, namespace, **kwargs):
    return Calculations(namespace=namespace, input_string=source, **kwargs)


def _namespace(**values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown}
    namespace.update(values)
    return namespace


def _squeezed(text):
    return text.replace("\\ ", "").replace(" ", "")


UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "


def test_an_undefined_name_is_an_unknown_and_the_cell_carries_on():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    calc = _calc("h = c_p*(T_2 - T_1)\nq = 5\n", namespace)
    assert namespace["q"] == 5
    # unknowns never enter the namespace, so a re-run starts from the same place
    assert "h" not in namespace and "T_2" not in namespace
    output = calc.cell_output
    assert UNKNOWN + "h}}}" in output and UNKNOWN + "T_{2}}}}" in output
    assert "**Unknowns**" in output


def test_a_line_with_an_unknown_shows_its_symbolic_form_only():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    output = _squeezed(_calc("h = c_p*(T_2 - T_1)\n", namespace).cell_output)
    assert "300\\mathrm{K}" not in output  # no substituted form
    assert "1.005" not in output


def test_show_adds_the_substituted_form_and_the_result_with_unknowns_as_symbols():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    output = _squeezed(_calc("h = c_p*(T_2 - T_1)  #[show=snr]\n", namespace).cell_output)
    assert "300\\mathrm{K}" in output
    assert "1.005" + UNKNOWN.replace(" ", "") + "T_{2}}}}-301.5" in output


def test_the_notebook_default_for_lines_with_unknowns_is_a_setting(monkeypatch):
    monkeypatch.setattr(display, "unknown_stages", "sn")
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    output = _squeezed(_calc("h = c_p*(T_2 - T_1)\n", namespace).cell_output)
    assert "300\\mathrm{K}" in output and "-301.5" not in output


def test_the_setting_is_in_params():
    from kilojoule import params

    saved = params["display.unknown_show"]
    try:
        params["display.unknown_show"] = "snr"
        assert display.unknown_stages == "snr"
    finally:
        params["display.unknown_show"] = saved


def test_later_lines_see_the_target_as_an_unknown_with_its_dependencies():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"), mdot=Quantity(2, "kg/s"))
    calc = _calc("h = c_p*(T_2 - T_1)\nQdot = mdot*h\n", namespace)
    entries = unknowns.registry(namespace).entries
    assert entries["h"].depends == ("T_2",)
    assert entries["Qdot"].depends == ("h",)
    # a name that gives units (Qdot: power) keeps them, rather than kJ/s
    assert entries["Qdot"].value.units == kilojoule.ureg.kW
    assert UNKNOWN + "\\dot{Q}}}}" in calc.cell_output


def test_an_unknown_from_an_earlier_cell_is_still_unknown():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    _calc("h = c_p*(T_2 - T_1)\n", namespace)
    calc = _calc("u = 2*h\n", namespace)
    assert "u" not in namespace
    assert "from an earlier cell" in calc.cell_output


def test_units_come_from_the_name():
    value = unknowns.units_from_name("T_s")
    assert value == (kilojoule.states.dict["T"].units, kilojoule.states.dict["T"].display_units)
    assert unknowns.units_from_name("h_2")[0] == kilojoule.states.dict["h"].units
    assert unknowns.units_from_name("T2")[0] == kilojoule.states.dict["T"].units
    assert unknowns.units_from_name("Wdot_net")[0] == kilojoule.states.dict["Xdot"].units
    assert unknowns.units_from_name("zeta") == (None, None)


def test_a_line_that_needs_numbers_makes_its_target_unknown():
    """np.sqrt and property lookups can't take a symbol: the line isn't
    worked out, and its target is an unknown in the units its name gives"""
    import numpy as np

    namespace = _namespace(np=np)
    calc = _calc("h_3 = np.sqrt(T_2)\nq = 1\n", namespace)
    entry = unknowns.registry(namespace).entries["h_3"]
    assert entry.depends == ("T_2",) and entry.units_from == "name"
    assert namespace["q"] == 1 and "h_3" not in namespace
    assert UNKNOWN + "h_{3}}}}" in calc.cell_output


def test_a_name_that_held_a_value_is_removed_with_a_note():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"), h=Quantity(5, "kJ/kg"))
    calc = _calc("h = c_p*(T_2 - T_1)\n", namespace)
    assert "h" not in namespace
    assert "It held $5" in calc.cell_output and "removed" in calc.cell_output


def test_a_name_gets_its_value_back_once_its_line_is_known():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    _calc("h = c_p*(T_2 - T_1)\n", namespace)
    namespace["T_2"] = Quantity(400, "K")
    calc = _calc("h = c_p*(T_2 - T_1)\n", namespace)
    assert namespace["h"].to("kJ/kg").magnitude == pytest.approx(100.5)
    assert "h" not in unknowns.registry(namespace).entries
    assert "**Unknowns**" not in calc.cell_output


def test_a_declared_unknown():
    namespace = _namespace()
    calc = _calc('T_s = Unknown("degC")\ny = 2*T_s\n', namespace)
    entries = unknowns.registry(namespace).entries
    assert entries["T_s"].kind == "declared"
    assert entries["y"].depends == ("T_s",)
    output = calc.cell_output
    assert "&=  {?}" in output and "\\text{unknown}" not in output and "is declared unknown on line 2" in output


def test_an_unknown_given_its_name_is_declared_as_one_without():
    namespace = _namespace(A=Quantity(6, "m^2"))
    calc = _calc('L = Unknown("m", name="L")\ny = 2*L\nw = Unknown("m", name="width")\nA == L*w\nw == y/4\n',
                 namespace, solve=True)
    assert "L &=  {?}" in calc.cell_output and "w &=  {?}" in calc.cell_output
    assert namespace["L"].to("m").magnitude == pytest.approx(12**0.5)
    assert namespace["w"].to("m").magnitude == pytest.approx(3**0.5)  # under the name it's assigned to
    assert namespace["y"].to("m").magnitude == pytest.approx(2*12**0.5) and "width" not in namespace


def test_only_the_unknown_itself_is_a_declaration():
    for L in (Unknown("m"), Unknown("m", name="L"), Unknown(name="L")):
        assert unknowns.is_declaration(L)
        assert not unknowns.is_declaration(2*L) and not unknowns.is_declaration(L/2)
    assert not unknowns.is_declaration(Unknown("m", name="L").to("cm"))
    namespace = _namespace()
    _calc('L = Unknown("m", name="L")\ny = L\nz = L.to("cm")\n', namespace)
    entries = unknowns.registry(namespace).entries
    assert entries["L"].kind == "declared"
    assert (entries["y"].kind, entries["y"].depends) == ("depends", ("L",))
    assert (entries["z"].kind, entries["z"].depends) == ("depends", ("L",))


def test_unknown_works_in_plain_python():
    T = Unknown("degC")
    assert unknowns.is_unknown(T)
    assert T.units == kilojoule.ureg.K
    assert str(Unknown("kJ/kg", name="h_2").magnitude) == "h_2"
    assert unknowns.is_unknown(Unknown())  # no units: a plain symbol


def test_an_unknown_temperature_is_labeled_in_its_display_unit():
    # kept in K, but shown in degC as a known temperature is (kj.Summary
    # of a Find section showed "unknown K")
    assert display.numeric_to_string(Unknown("degC")).endswith(
        display.numeric_to_string(Quantity(1, "degC")).split("1", 1)[1].rstrip())
    assert "{}^{\\circ}F" in display.numeric_to_string(Unknown("degF"))
    assert display.numeric_to_string(Unknown("K")).endswith("\\mathrm{K}")
    # an expression of unknowns has no number to relabel without the offset
    assert display.numeric_to_string(Unknown("degC") + Quantity(5, "delta_degC")).endswith("\\mathrm{K}")


def test_a_comprehension_index_isnt_an_unknown():
    namespace = _namespace(c_p=Quantity(1, "kJ/kg/K"))
    calc = _calc("w = sum(c_p*T_3 for i in range(2))\nv = [c_p*T_4 for j in range(2)]\n", namespace)
    used = set(calc.lenient.used)
    assert used == {"T_3", "T_4"}
    assert unknowns.registry(namespace).entries["w"].depends == ("T_3",)


def test_a_lambda_argument_isnt_an_unknown():
    namespace = _namespace()
    calc = _calc("f = lambda t: t*a\ny = f(2)\n", namespace)
    assert set(calc.lenient.used) == {"a"}
    assert unknowns.registry(namespace).entries["y"].depends == ("a",)


def test_close_matches_are_suggested_only_for_likely_typos():
    namespace = _namespace(h_1=Quantity(5, "kJ/kg"), T_1=Quantity(300, "K"), mdot_air=Quantity(1, "kg/s"))
    calc = _calc("a = h_l\nb = T_2\nc = mdot_iar\n", namespace)
    output = calc.cell_output
    assert "did you mean `h_1`?" in output
    assert "did you mean `mdot_air`?" in output
    assert "did you mean `T_1`" not in output


def test_an_expression_with_an_unknown_isnt_run():
    namespace = _namespace(log=[])
    calc = _calc("log.append(x + 1)\n'after'\n", namespace)
    # not run, so no unknown ends up in the list
    assert namespace["log"] == []
    assert "Line 2 wasn't run" in calc.cell_output and "after" in calc.cell_output


def test_a_loop_that_uses_an_unknown_is_skipped_and_its_targets_are_unknowns():
    namespace = _namespace()
    calc = _calc("for i in range(3):\n    total = i*rate\nq = 1\n", namespace)
    assert namespace["q"] == 1
    entries = unknowns.registry(namespace).entries
    assert entries["total"].depends == ("rate",)
    assert "Line 2 wasn't run" in calc.cell_output


def test_strict_stops_at_the_first_undefined_name():
    namespace = _namespace()
    with pytest.raises(NameError):
        _calc("x = y + 1\nq = 1\n", namespace, strict=True)
    assert "q" not in namespace


def test_a_function_that_finds_its_callers_namespace_sees_the_notebooks():
    """Summary() looks up names in its caller's namespace: with unknowns
    the caller's local namespace is the lenient one, which stands in for
    the notebook's"""
    from kilojoule.common import get_caller_namespace

    namespace = _namespace(seen=[], get_caller_namespace=get_caller_namespace)
    namespace["probe"] = lambda: namespace["seen"].append(get_caller_namespace(2))
    _calc("a = x\nprobe()\n", namespace)
    (seen,) = namespace["seen"]
    assert seen is namespace


def test_setup_forgets_the_unknowns():
    namespace = _namespace()
    _calc("a = x\n", namespace)
    assert unknowns.registry(namespace).entries
    kilojoule.setup("thermo", quiet=True)
    assert not unknowns.registry(namespace).entries


def test_a_known_cell_is_unchanged():
    namespace = _namespace(a=2)
    calc = _calc("b = 3*a\n", namespace)
    assert namespace["b"] == 6
    assert "\\color" not in calc.cell_output and "Unknowns" not in calc.cell_output


def test_a_line_that_calls_a_function_with_an_unknown_doesnt_run_it():
    """A function could keep the unknown (a list, a table's fix()): the
    line's result isn't worked out, and its target is an unknown"""
    kept = []
    namespace = _namespace(keep=lambda value: kept.append(value) or value)
    calc = _calc("h_2 = keep(T_2)\n", namespace)
    assert kept == []
    entry = unknowns.registry(namespace).entries["h_2"]
    assert entry.depends == ("T_2",) and entry.units_from == "name"
    assert UNKNOWN + "h_{2}}}}" in calc.cell_output


def test_arithmetic_and_numpy_calls_are_worked_out():
    import numpy as np

    namespace = _namespace(np=np, c=Quantity(2, "m/s"))
    _calc("v = abs(c*t) + np.cos(0)*c*t  #[show=r]\n", namespace)
    entry = unknowns.registry(namespace).entries["v"]
    assert entry.units_from == "equation"


def test_a_notebooks_own_sympy_symbols_arent_unknowns():
    """Code that runs in plain Python gives the same values in a
    %%kilojoule cell: a notebook that works with sympy itself must not have
    its symbols taken for kiloJoule's unknowns."""
    import sympy

    namespace = _namespace(symbols=sympy.symbols)
    calc = _calc("x, y = symbols('x y')\nu = x + y\n", namespace)
    assert namespace["u"] == sympy.Symbol("x") + sympy.Symbol("y")
    assert "\\color" not in calc.cell_output and "Unknowns" not in calc.cell_output
    assert not unknowns.is_unknown(namespace["u"])
    # mixed with an unknown, it is one
    _calc("w = u*T_2\n", namespace)
    assert unknowns.registry(namespace).entries["w"].depends == ("T_2",)


# ---------------------------------------------------------------- tables


def _table(**values):
    """kj.states, set up for thermo in kSI with T in °C, and its T, p and
    h columns as names (the _fresh fixture removes the columns a test adds)"""
    kilojoule.setup("thermo", units="kSI", T="degC", quiet=True)
    states = kilojoule.states
    for state, value in values.items():
        states.dict["T"][state.lstrip("T")] = value
    columns = {name: states.dict[name] for name in ("T", "p", "h")}
    return states, _namespace(states=states, c_p=Quantity(1.005, "kJ/kg/K"), **columns)


def test_an_unknown_keeps_its_right_side_for_the_solver():
    namespace = _namespace(T_1=Quantity(300, "K"), c_p=Quantity(1.005, "kJ/kg/K"))
    _calc("h = c_p*(T_2 - T_1)\n", namespace)
    entry = unknowns.registry(namespace).entries["h"]
    assert entry.source == "c_p * (T_2 - T_1)"
    assert unknowns.unknown_names(entry.expression) == {"T_2"}


def test_a_table_entry_with_unknowns_is_remembered_and_not_stored():
    states, namespace = _table(T1=Quantity(300, "K"))
    calc = _calc("T[2] = T[1] + dT\n", namespace)
    assert "2" not in states.dict["T"].dict  # nothing added to the table
    entry = unknowns.registry(namespace).entries["T[2]"]
    assert (entry.kind, entry.source, entry.depends) == ("depends", "T[1] + dT", ("dT",))
    assert entry.column is states.dict["T"] and entry.state == "2"
    assert entry.value.units == ureg.K
    assert UNKNOWN + "{T}_{ 2 }}}}" in calc.cell_output


def test_a_table_entry_written_as_a_table_cell_is_remembered_too():
    states, namespace = _table(T1=Quantity(300, "K"))
    _calc("states[2, 'T'] = T[1] + dT\n", namespace)
    assert "2" not in states.dict["T"].dict
    assert "T[2]" in unknowns.registry(namespace).entries


def test_later_lines_use_the_remembered_table_entry():
    states, namespace = _table(T1=Quantity(300, "K"))
    calc = _calc("T[2] = T[1] + dT\nh[2] = c_p*T[2]\n", namespace)
    assert states.dict["h"].dict == {}
    entry = unknowns.registry(namespace).entries["h[2]"]
    assert entry.depends == ("T[2]",) and entry.value.units == ureg.kJ / ureg.kg
    assert "c_{p}  \\cdot  " + UNKNOWN + "{T}_{ 2 }}}}" in calc.cell_output


def test_a_table_value_from_an_earlier_run_is_removed_with_a_note():
    states, namespace = _table(T1=Quantity(300, "K"), T2=Quantity(400, "K"))
    calc = _calc("T[2] = T[1] + dT\n", namespace)
    assert "2" not in states.dict["T"].dict
    assert "The table held" in calc.cell_output and "that's removed" in calc.cell_output


def test_a_table_entry_gets_its_value_once_its_line_is_known():
    states, namespace = _table(T1=Quantity(300, "K"))
    source = "T[2] = T[1] + dT\n"
    _calc(source, namespace)
    namespace["dT"] = Quantity(20, "delta_degC")
    _calc(source, namespace)
    assert states.dict["T"][2] == Quantity(320, "K")
    assert "T[2]" not in unknowns.registry(namespace).entries


def test_an_entry_the_table_doesnt_have_is_an_unknown_in_its_columns_units():
    states, namespace = _table(T1=Quantity(300, "K"))
    calc = _calc("x = T[5]*2\ny = states[6, 'T']\n", namespace)
    entries = unknowns.registry(namespace).entries
    assert entries["x"].depends == ("T[5]",) and entries["y"].depends == ("T[6]",)
    assert entries["T[5]"].kind == "undefined" and entries["T[5]"].value.units == ureg.K
    assert "isn't in the table" in calc.cell_output and "from its column" in calc.cell_output
    assert set(states.dict["T"].dict) == {"1"}


def test_code_outside_the_cell_still_gets_KeyError_for_a_missing_entry():
    # states.fix looks for a state's properties this way
    states, namespace = _table(T1=Quantity(300, "K"))
    library = {}
    exec("def peek(column):\n    return column[5]\n", library)
    namespace["peek"] = library["peek"]
    with pytest.raises(KeyError):
        _calc("x = peek(T)\n", namespace)


def test_a_notebook_function_cant_put_an_unknown_in_the_table():
    states, namespace = _table(T1=Quantity(300, "K"))
    exec("def fill():\n    T[4] = T[1]*r\n", namespace)
    _calc("fill()\n", namespace)
    assert "4" not in states.dict["T"].dict
    assert unknowns.registry(namespace).entries["T[4]"].depends == ("r",)


def test_a_table_entry_outside_showcalc_is_unchanged():
    states, namespace = _table(T1=Quantity(300, "K"))
    with pytest.raises(KeyError):
        states.dict["T"][5]


def test_a_comprehension_index_left_in_the_namespace_isnt_a_table_unknown():
    # mass fractions: i is 'm' from an earlier loop, and M['m'] is what the
    # line is working out
    states = kilojoule.QuantityTable({"M": "kg/kmol", "y": ""}, unit_system="kSI_C")
    M, y = states.dict["M"], states.dict["y"]
    for gas, mass, fraction in (("N2", 28.013, 0.79), ("O2", 31.999, 0.21)):
        M[gas], y[gas] = Quantity(mass, "kg/kmol"), fraction
    namespace = _namespace(states=states, M=M, y=y, i="m")
    calc = _calc("M['m'] = sum(y[i]*M[i] for i in ['N2', 'O2'])\n", namespace)
    assert "**Unknowns**" not in calc.cell_output
    assert M["m"].to("kg/kmol").magnitude == pytest.approx(0.79*28.013 + 0.21*31.999)


# ------------------------------------------------- elements of undefined names


def test_an_undefined_name_used_with_an_index_gives_an_unknown_per_element():
    namespace = _namespace(dT=Quantity(10, "delta_degC"))
    calc = _calc("q = cp[3]*dT\n", namespace)
    entries = unknowns.registry(namespace).entries
    assert entries["cp[3]"].kind == "undefined" and entries["cp[3]"].base == "cp" and entries["cp[3]"].index == 3
    assert "cp" not in entries and "cp" not in namespace
    assert entries["q"].depends == ("cp[3]",)
    assert UNKNOWN + "{ \\mathrm{cp} }_{ 3 }}}}" in calc.cell_output


def test_an_element_takes_its_units_from_the_name():
    namespace = _namespace()
    _calc("x = h[4]*2\n", namespace)
    entry = unknowns.registry(namespace).entries["h[4]"]
    assert entry.value.units == ureg.kJ / ureg.kg and entry.units_from == "name"


def test_an_element_target_is_remembered_with_its_right_side():
    namespace = _namespace(dT=Quantity(10, "delta_degC"))
    _calc("h[4] = cp[3]*dT\n", namespace)
    entry = unknowns.registry(namespace).entries["h[4]"]
    assert (entry.kind, entry.source, entry.depends) == ("depends", "cp[3] * dT", ("cp[3]",))
    assert "h" not in namespace


def test_elements_in_a_comprehension_are_unknowns():
    namespace = _namespace()
    calc = _calc("r = sum(cp[i] for i in [1, 2])\n", namespace)
    entry = unknowns.registry(namespace).entries["r"]
    assert entry.depends == ("cp[1]", "cp[2]")
    assert unknowns.unknown_names(entry.expression) == {"cp[1]", "cp[2]"}
    assert UNKNOWN + "{\\mathrm{cp}}_{ i }}}}" in calc.cell_output


def test_an_element_can_be_declared():
    namespace = _namespace(dT=Quantity(10, "delta_degC"))
    _calc("cp[3] = Unknown('kJ/kg/K')\nq = cp[3]*dT\n", namespace)
    entries = unknowns.registry(namespace).entries
    assert entries["cp[3]"].kind == "declared"
    assert entries["q"].value.units == ureg.kJ / ureg.kg


def test_a_known_value_for_an_element_goes_into_kj_states_whatever_the_notebook_calls_it():
    # kj.states, not a name in the namespace: a notebook that
    # rebinds `states` still gets the table
    namespace = _namespace(states=[1, 2, 3])
    calc = _calc("zeta[2] = 5\n", namespace)
    assert namespace["zeta"] is kilojoule.states.dict["zeta"] and namespace["states"] == [1, 2, 3]
    assert "adds a column" in calc.cell_output and "`kj.states`" in calc.cell_output


def test_a_name_used_alone_too_is_one_unknown():
    namespace = _namespace()
    _calc("x = cp + cp[3]\n", namespace)
    entries = unknowns.registry(namespace).entries
    assert "cp" in entries and "cp[3]" not in entries


def test_a_likely_typo_of_an_indexed_name_is_suggested():
    namespace = _namespace(c_p={3: Quantity(1.005, "kJ/kg/K")})
    calc = _calc("x = c_P[3]*2\n", namespace)
    assert "did you mean `c_p`?" in calc.cell_output


# ---------------------------------------------------------------- auto columns


def test_a_known_value_for_an_element_of_an_undefined_name_adds_a_column():
    states, namespace = _table()
    calc = _calc("cp[3] = Quantity(4.18, 'kJ/kg/K')\nq = cp[3]*2\n", namespace)
    column = namespace["cp"]
    assert states.dict["cp"] is column and "cp" in states.columns
    assert column[3] == Quantity(4.18, "kJ/kg/K") and column.units == ureg.kJ / ureg.kg / ureg.K
    assert namespace["q"] == Quantity(8.36, "kJ/kg/K")
    output = calc.cell_output
    assert "**New columns**" in output and "**Unknowns**" not in output and r"\bullet" not in output  # nothing in it is marked unknown
    assert "`cp` wasn't defined, so line 2 adds a column" in output and "from its value" in output
    # what plain Python needs instead
    assert "`cp = states.add_property('cp', units='kJ/K/kg')`" in output


def test_a_new_column_takes_its_units_from_the_name():
    states, namespace = _table()
    _calc("h_x[1] = 5\nzeta[1] = 2\n", namespace)
    assert namespace["h_x"].units == kilojoule.states.dict["h"].units
    assert namespace["h_x"][1].magnitude == 5
    assert unknowns.registry(namespace).columns["h_x"].units_from == "name"
    # no units from the name or the value: dimensionless
    assert namespace["zeta"][1] == Quantity(2, "")
    assert unknowns.registry(namespace).columns["zeta"].units_from is None


def test_a_dimensionless_column_says_so():
    states, namespace = _table()
    calc = _calc("zeta[1] = 2\n", namespace)
    assert "dimensionless: its value has no units" in calc.cell_output
    assert "units='')" in calc.cell_output


def test_a_hidden_column_of_the_table_is_used():
    states, namespace = _table()
    states.add_property("rho", units="kg/m^3")
    states.remove_property("rho")
    calc = _calc("rho[1] = Quantity(1000, 'kg/m^3')\n", namespace)
    assert namespace["rho"] is states.dict["rho"] and "rho" in states.columns
    assert "uses the `states` column" in calc.cell_output
    assert "`rho = states.add_property('rho')`" in calc.cell_output


def test_earlier_element_unknowns_become_entries_of_the_new_column():
    states, namespace = _table()
    _calc("q = cp[2]*2\n", namespace)
    _calc("cp[3] = Quantity(4.18, 'kJ/kg/K')\n", namespace)
    entries = unknowns.registry(namespace).entries
    entry = entries["cp[2]"]
    assert isinstance(entry.name, unknowns.Cell) and entry.column is namespace["cp"] and entry.state == "2"
    assert entry.base is None and entries["q"].depends == ("cp[2]",)


def test_a_rerun_shows_the_same_note():
    """Running the cell again gives the same output"""
    states, namespace = _table()
    source = "cp[3] = Quantity(4.18, 'kJ/kg/K')\n"
    first = _calc(source, namespace).cell_output
    again = _calc(source, namespace).cell_output
    assert "**New columns**" in first and first == again
    # another line that stores in the column isn't noted
    assert "New columns" not in _calc("cp[4] = Quantity(4.0, 'kJ/kg/K')\n", namespace).cell_output


def test_setup_takes_the_new_columns_away():
    states, namespace = _table()
    _calc("cp[3] = 4.18\n", namespace)
    unknowns.reset()
    assert "cp" not in namespace and "cp" not in states.dict and "cp" not in states.columns


def test_a_likely_typo_is_suggested_for_a_new_column():
    states, namespace = _table()
    calc = _calc("c_P[1] = Quantity(1.005, 'kJ/kg/K')\n", namespace)
    assert "did you mean `c_p`?" in calc.cell_output


def test_a_name_that_is_an_unknown_itself_doesnt_become_a_column():
    states, namespace = _table()
    calc = _calc("cp = x*2\ncp[3] = 4.18\n", namespace)
    assert "cp" not in namespace and "cp" not in states.dict
    assert "Line 3 wasn't run" in calc.cell_output


def test_a_value_that_isnt_a_number_doesnt_make_a_column():
    states, namespace = _table()
    calc = _calc("phase_x[1] = 'liquid'\n", namespace)
    assert "phase_x" not in namespace and "phase_x" not in states.dict
    assert "Line 2 wasn't run" in calc.cell_output


def test_tuple_targets_add_a_column_each():
    states, namespace = _table()
    _calc("a[1], b[1] = 1, Quantity(2, 'm')\n", namespace)
    assert namespace["a"][1] == Quantity(1, "") and namespace["b"][1] == Quantity(2, "m")


def test_a_plain_cell_still_raises_NameError():
    states, namespace = _table()
    with pytest.raises(NameError):
        exec("cp[3] = 4.18", namespace)
    with pytest.raises(NameError):
        _calc("cp[3] = 4.18\n", namespace, strict=True)


def test_an_unknown_prints_outside_showcalc():
    u = Unknown("K")
    name = str(u.magnitude)
    assert re.fullmatch(r"_unknown\d+", name)
    assert str(u) == f"{name} K"  # the default .5g~P is a number format
    assert str(2 * u) == f"2*{name} K"
    assert f"{u - Quantity(300, 'K'):~L}" == r"unknown - 300\ \mathrm{K}"
    assert u._repr_latex_() == r"$unknown\ \mathrm{K}$"
    assert str(Quantity(1.23456789, "kJ/kg", exact=True)) == "1.2346 kJ/kg"  # a number still has the default format
    assert str(Quantity(1.23456789, "kJ/kg")) == "(1.234567890 ± 0.000000006) kJ/kg"  # one typed, to its last digit


def test_two_unknowns_with_no_name_print_with_different_ones():
    x, y = Unknown("m"), Unknown("m")
    first, second = str(x.magnitude), str(y.magnitude)
    assert first != second and first.startswith("_unknown") and second.startswith("_unknown")
    assert str((x*y).magnitude) in (f"{first}*{second}", f"{second}*{first}")
    assert str(x.magnitude) == first  # the same one each time
    namespace = _namespace(pair=(x, y))
    output = _calc("c = pair[0] + 2*pair[1]\n", namespace).cell_output
    assert first[1:] not in output and second[1:] not in output  # a cell shows what it did


# ------------------------------------------------------- placeholders


def test_a_placeholder_is_an_unknown_still_to_do_in_its_unit_comments_units():
    namespace = _namespace(Wdot_T=Quantity(5, "MW"))
    calc = _calc("Wdot_T = ...   # [MW]\nWdot_net = Wdot_T - Quantity(1, 'MW')\n", namespace)
    output = calc.cell_output
    # the target, marked as an unknown, equal to a ?, in its units; the unit comment isn't shown
    assert _squeezed(UNKNOWN + r"\dot{W}_{T}}}}&={?}\mathrm{MW}") in _squeezed(output)
    assert "[MW]" not in output
    assert r"is still to do (line 2); units MW. It held $5\ \mathrm{MW}$ before this run; that's removed" in output
    # bound to nothing, and later lines use it as an unknown
    assert "Wdot_T" not in namespace and "Wdot_net" not in namespace
    assert "depends on" in output
    entry = unknowns.registry(namespace).entries["Wdot_T"]
    assert entry.kind == "placeholder" and entry.units_from == "comment"
    # nothing calculates it: no equation for the solver but the later line's
    assert [rel.target for rel in unknowns.registry(namespace).relations] == ["Wdot_net"]


def test_a_placeholder_without_a_unit_comment_takes_its_names_or_columns_units():
    states, namespace = _table()
    calc = _calc("h_2 = ...\nT[2] = ...\neta = ...  # []\nanswer = ...\n", namespace)
    output = calc.cell_output
    assert "units kJ/kg from its name" in output
    assert "units °C from its column" in output
    assert "\\eta}}}$ is still to do (line 4); units dimensionless" in output
    assert "no units: give them in a comment, `answer = ...   # [kJ/kg]`" in output
    assert "2" not in states.dict["T"].dict  # the table isn't changed


def test_a_unit_comment_pint_doesnt_know_is_ignored_with_a_warning(caplog):
    calc = _calc("c = ...  # [furlongs per frob]\n", _namespace())
    assert "isn't a unit kiloJoule knows" in caplog.text
    assert "no units" in calc.cell_output


def test_a_placeholder_is_plain_python_outside_lenient_mode():
    namespace = _namespace()
    _calc("x = ...  # [MW]\n", namespace, strict=True)
    assert namespace["x"] is Ellipsis
    exec("y = ...", namespace)
    assert namespace["y"] is Ellipsis


def test_a_placeholder_used_in_a_later_cell_is_listed_as_still_to_do():
    namespace = _namespace()
    _calc("Q = ...  # [kJ]\n", namespace)
    output = _calc("W = Q*2\n", namespace).cell_output
    assert "is still to do, in an earlier cell; used on line 2" in output


# ------------------------------------------------------------- find


def test_find_saves_each_targets_units_in_the_outputs_metadata(monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda *args, **kwargs: shown.append(kwargs))
    states, namespace = _table()
    _calc("x = Quantity(3, 'kJ/kg')  #[find]\n"
          "y, z = Quantity(2, 'degC'), 4  #[2 find]\n"
          "#[find]\n"
          "T[1] = Quantity(25, 'degC')\n"
          "eta = Quantity(0.4, '')  #[find]\n"
          "count = ...  #[find]\n", namespace)
    saved = shown[-1]["metadata"]["kilojoule"]
    # each value, for the students' hash file
    values = {f["target"]: f.pop("value", None) for f in saved["find"]}
    assert values["x"] == {"base": 3000.0, "base_units": "m**2/s**2", "units": "kJ/kg"}
    assert values["T[1]"] == {"base": 298.15, "base_units": "K", "units": "degC"}
    assert values["z"] == {"base": 4.0, "base_units": "", "units": ""} and values["count"] is None
    assert saved["find"] == [
        {"target": "x", "units": "kJ/kg", "line": 2},
        {"target": "y", "units": "degC", "line": 3},
        {"target": "z", "units": None, "line": 3},
        {"target": "T[1]", "units": "degC", "line": 5},
        {"target": "eta", "units": "", "line": 6},
        {"target": "count", "units": None, "line": 7},
    ]
    assert [item["points"] for item in saved["rubric"]["items"]] == [2.0]


def test_find_in_a_loops_body_saves_the_units_the_loop_ends_with(monkeypatch, caplog):
    shown = []
    monkeypatch.setattr(display, "display", lambda *args, **kwargs: shown.append(kwargs))
    _calc("T = Quantity(30, 'degC')\n"
          "while True:\n"
          "    h = Quantity(5, 'kW')  #[find]\n"
          "    #[find]\n"
          "    T = Quantity(40, 'degC')\n"
          "    break\n", _namespace())
    saved = shown[-1]["metadata"]["kilojoule"]
    assert [f.pop("value")["base"] for f in saved["find"]] == [5000.0, 313.15]  # as the loop left them
    assert saved["find"] == [
        {"target": "h", "units": "kW", "line": 4},
        {"target": "T", "units": "degC", "line": 6},
    ]
    assert "assigns nothing" not in caplog.text


def test_an_answers_units_are_written_as_a_unit_comment_types_them():
    from kilojoule.display import _units_text

    assert _units_text(Quantity(5, "W/m^2/delta_degC")) == "W/delta_degC/m**2"
    assert _units_text(Quantity(5, "degF")) == "degF"
    assert _units_text(5) is None


def test_find_on_a_statement_that_assigns_nothing_warns(caplog):
    _calc("print(1)  #[find]\n", _namespace())
    assert "this one assigns nothing" in caplog.text
