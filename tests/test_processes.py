# -*- coding: utf-8 -*-
"""Tests for the processes table: heat transfer and work by
process next to the states table, q[2, 3] for 2->3, net sums around a
cycle, and plots drawn from a process's states and path."""

import matplotlib

matplotlib.use("Agg")

import pytest

import kilojoule
import kilojoule.symbols
from kilojoule import display, idealgas, params, setup
from kilojoule._setup import PRESETS, PROCESS_COLUMNS, configure_processes, configure_states
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations, Summary, to_latex
from kilojoule.organization import (
    ColumnRange,
    ProcessColumn,
    ProcessRow,
    ProcessTable,
    QuantityTable,
    default_process_caption,
    entry_names,
    process_id,
)
from kilojoule.units import Quantity


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    params.reset()
    unknowns.reset()
    configure_states(kilojoule.states, "thermo", "kSI", "K")
    configure_processes(kilojoule.processes, "thermo", "kSI", "K")
    yield
    unknowns.reset()
    params.reset(user_file=False)
    configure_states(kilojoule.states, "thermo", "kSI", "K")
    configure_processes(kilojoule.processes, "thermo", "kSI", "K")


def kJ_kg(value):
    return Quantity(value, "kJ/kg")


def table():
    states = QuantityTable(["T", "p", "s", "v"], unit_system="kSI")
    processes = ProcessTable(["q", "w"], states=states, unit_system="kSI")
    return states, processes


# ----------------------------------------------------------------- IDs


@pytest.mark.parametrize("key, expected", [
    ((2, 3), "2-3"), (("2s", 3), "2s-3"), ("2-3", "2-3"), ("comp", "comp"), (5, "5"),
])
def test_a_process_id(key, expected):
    assert process_id(key) == expected


def test_a_pair_of_states_and_its_text_name_the_same_entry():
    _, processes = table()
    q = processes.columns["q"]
    q[2, 3] = kJ_kg(100)
    assert q["2-3"] == kJ_kg(100)
    assert (2, 3) in q and "2-3" in q and (3, 2) not in q
    del q["2-3"]
    assert (2, 3) not in q


def test_a_process_has_three_states_raises():
    _, processes = table()
    with pytest.raises(KeyError, match="from one state to another"):
        processes.columns["q"][1, 2, 3] = kJ_kg(1)


def test_rows_are_in_natural_order_then_named_processes():
    _, processes = table()
    q = processes.columns["q"]
    for key in [(10, 11), "comp", (2, 3), (1, 2)]:
        q[key] = kJ_kg(1)
    assert list(processes) == ["1-2", "2-3", "10-11", "comp"]
    assert len(processes) == 4 and (2, 3) in processes and "turb" not in processes
    assert q.states == list(processes)


def test_a_column_iterates_its_values_in_the_tables_order():
    _, processes = table()
    q = processes.columns["q"]
    q[2, 3], q[1, 2] = kJ_kg(2), kJ_kg(1)
    assert list(q) == [kJ_kg(1), kJ_kg(2)]
    assert q.items() == [("1-2", kJ_kg(1)), ("2-3", kJ_kg(2))]


def test_a_process_column_takes_no_range_but_all_of_it():
    _, processes = table()
    q = processes.columns["q"]
    q[1, 2], q["comp"] = kJ_kg(1), kJ_kg(2)
    everything = q[:]
    assert isinstance(everything, ColumnRange)
    assert entry_names(everything) == ["q[1, 2]", "q['comp']"]
    with pytest.raises(TypeError, match="no ranges"):
        q[1:3]


# ---------------------------------------------------------- the table


def test_entries_through_the_table():
    _, processes = table()
    processes[2, 3, "q"] = kJ_kg(50)
    processes["comp", "w"] = kJ_kg(-20)
    processes[2, 3, "path"] = "isobaric"
    assert processes[2, 3, "q"] == kJ_kg(50)
    assert processes["2-3", "q"] == kJ_kg(50)
    assert processes["comp", "w"] == kJ_kg(-20)
    row = processes[2, 3]
    assert isinstance(row, ProcessRow)
    assert row == {"path": "isobaric", "q": kJ_kg(50), "ID": "2-3"}


def test_a_new_column_through_the_table():
    _, processes = table()
    processes[1, 2, "Qdot"] = Quantity(3, "kW")
    assert "Qdot" in processes.columns
    assert isinstance(processes.columns["Qdot"], ProcessColumn)


def test_setting_a_whole_process_raises():
    _, processes = table()
    with pytest.raises(IndexError, match="one entry"):
        processes[2, 3] = kJ_kg(1)


def test_a_path_is_text():
    _, processes = table()
    with pytest.raises(TypeError, match="text"):
        processes[2, 3, "path"] = 5


def test_a_process_finds_its_states():
    states, processes = table()
    states[1, "T"], states[2, "T"] = Quantity(300, "K"), Quantity(600, "K")
    processes[1, 2, "q"] = kJ_kg(1)
    row = processes[1, 2]
    assert row.state_ids == ("1", "2")
    assert row.begin["T"] == Quantity(300, "K") and row.end["T"] == Quantity(600, "K")
    with pytest.raises(KeyError, match="no state 3"):
        processes[2, 3].end


def test_a_named_process_gets_its_states_from_add():
    states, processes = table()
    states[1, "T"], states[2, "T"] = Quantity(300, "K"), Quantity(600, "K")
    with pytest.raises(KeyError, match="has no states"):
        processes["comp"].begin
    row = processes.add("comp", 1, 2, path="isentropic")
    assert row.state_ids == ("1", "2") and row["path"] == "isentropic"
    assert row.end["T"] == Quantity(600, "K")
    assert "comp" in processes  # with no values yet
    processes.add(2, 3, path="isobaric")
    assert processes[2, 3, "path"] == "isobaric"
    with pytest.raises(ValueError, match="has those states"):
        processes.add("4-5", 1, 2)


def test_deleting_a_process():
    _, processes = table()
    processes.add("comp", 1, 2)
    processes["comp", "q"] = kJ_kg(1)
    del processes["comp"]
    assert "comp" not in processes and processes.state_ids("comp") is None


def test_values_keep_their_substance_and_no_substance_column():
    _, processes = table()
    q = processes.columns["q"]
    q[1, 2] = Quantity(5, "kJ/kg_water")
    assert "kg_water" in str(q[1, 2].units)
    assert "substance" not in processes.dict


# ------------------------------------------------------------ net sums


def test_net_adds_a_cycle_with_signs():
    _, processes = table()
    q = processes.columns["q"]
    q[1, 2], q[2, 3], q[3, 1] = kJ_kg(0), kJ_kg(500), kJ_kg(-300)
    assert q.net(1, 2, 3) == kJ_kg(200)
    assert q.cycle(1, 2, 3) == ["1-2", "2-3", "3-1"]


def test_net_leaves_out_a_process_with_no_entry():
    _, processes = table()
    w = processes.columns["w"]
    w[1, 2], w[3, 4] = kJ_kg(-250), kJ_kg(600)
    assert w.net(1, 2, 3, 4) == kJ_kg(350)


def test_net_of_nothing_is_zero_in_the_columns_units():
    _, processes = table()
    assert processes.columns["q"].net(1, 2) == kJ_kg(0)


def test_net_needs_a_cycle():
    _, processes = table()
    with pytest.raises(TypeError, match=r"q.net\(1, 2, 3, 4\)"):
        processes.columns["q"].net(1)


def test_cycle_names_itself_when_it_needs_more_states():
    _, processes = table()
    with pytest.raises(TypeError, match=r"^A cycle goes through two states or more.*q.cycle\(1, 2, 3, 4\); got 1$"):
        processes.columns["q"].cycle(1)
    with pytest.raises(TypeError, match="got none$"):
        processes.columns["q"].cycle()


# ------------------------------------------------------------- display


def test_display_shows_processes_with_arrows_and_the_path_first():
    _, processes = table()
    processes[1, 2, "q"] = kJ_kg(10)
    processes["comp", "w"] = kJ_kg(-5)
    processes[1, 2, "path"] = "isobaric"
    html = processes.display(show=False)
    assert f"<caption>{default_process_caption}</caption>" in html
    assert r"<th>$1 \to 2$</th>" in html and "<th>comp</th>" in html
    assert html.index("<th>path</th>") < html.index("$q$")
    assert processes.to_pandas(plainstr=True).index.tolist() == ["1-2", "comp"]
    one = processes.display(row=(1, 2), show=False)
    assert "isobaric" in one


@pytest.mark.parametrize("name, latex", [
    ("q[2,3]", r"{ q }_{ 2\to{}3 }"),
    ("q[2, 3]", r"{ q }_{ 2\to{}3 }"),
    ("q['2-3']", r"{ q }_{ 2\to{}3 }"),
    ("Wdot['2s', 3]", r"{ \dot{W} }_{ 2s\to{}3 }"),
])
def test_a_process_entrys_name_has_an_arrow(name, latex):
    assert to_latex(name, namespace={}).replace("  ", " ") == latex


def test_other_two_part_indices_keep_their_comma():
    assert r"\to" not in to_latex("A[1,2]", namespace={})
    assert r"\to" not in to_latex("q['comp']", namespace={})


# -------------------------------------------------- setup and Summary


def star():
    """A notebook's namespace after its two import lines"""
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    return namespace


def test_star_import_gives_the_processes_table_and_its_columns():
    names = star()
    assert "processes" not in names and names["kj"].processes is kilojoule.processes
    assert set(PROCESS_COLUMNS) <= set(kilojoule.symbols.__all__)
    for name in PROCESS_COLUMNS:
        assert names[name] is kilojoule.processes.dict[name], name
    assert kilojoule.processes.states_table is kilojoule.states


def test_setup_empties_processes_and_gives_the_presets_columns(capsys):
    kilojoule.q[1, 2] = kJ_kg(1)
    kilojoule.processes.add("comp", 1, 2)
    setup("thermo", units="kSI", T="degC")
    assert "states and processes tables empty" in capsys.readouterr().out
    assert len(kilojoule.processes) == 0
    assert list(kilojoule.processes.columns) == ["q", "w", "Q", "W", "Qdot", "Wdot"]
    assert kilojoule.q.units == "kJ/kg" and kilojoule.Q.units == "kJ"
    assert kilojoule.Qdot.units == "kW" and kilojoule.Wdot.units == "kW"


def test_units_follow_the_unit_system():
    setup("humid air", units="USCS", quiet=True)
    assert kilojoule.q.units == "Btu/lb" and kilojoule.W.units == "Btu"
    assert kilojoule.Qdot.units == "Btu/s" and kilojoule.Wdot.units == "hp"
    setup("thermo", units="SI", quiet=True)
    assert kilojoule.q.units == "J/kg" and kilojoule.Qdot.units == "W"


def test_fluids_and_heat_transfer_show_no_process_columns():
    for preset in ("fluids", "heat transfer"):
        setup(preset, quiet=True)
        assert list(kilojoule.processes.columns) == []
        assert PRESETS[preset].processes == {}
    kilojoule.Wdot["pump"] = Quantity(2, "W")
    assert list(kilojoule.processes.columns) == ["Wdot"]


def test_summary_shows_processes_after_states_and_only_with_a_process():
    setup("thermo", quiet=True)
    namespace = star()
    kilojoule.T[1] = Quantity(300, "K")
    html = str(Summary(namespace=namespace, show=False))
    assert "State Properties" in html and default_process_caption not in html
    kilojoule.q[1, 2] = kJ_kg(10)
    html = str(Summary(namespace=namespace, show=False))
    assert html.index("State Properties") < html.index(default_process_caption)


def test_summary_of_named_process_entries():
    setup("thermo", quiet=True)
    namespace = star()
    kilojoule.q[1, 2] = kJ_kg(10)
    text = str(Summary(kilojoule.q[:], namespace=namespace, show=False))
    assert r"{ q }_{ 1\to{}2 }" in text and "10" in text


# ------------------------------------------------------------ showcalc


def run(source):
    namespace = star()
    shown = []
    original = display.display
    display.display = lambda *items, **kwargs: shown.extend(getattr(i, "data", str(i)) for i in items)
    try:
        Calculations(namespace=namespace, input_string=source)
    finally:
        display.display = original
    return namespace, "\n".join(shown)


def test_showcalc_writes_a_process_with_an_arrow():
    setup("thermo", quiet=True)
    _, text = run("q[2,3] = Quantity(100, 'kJ/kg')\nq['comp'] = Quantity(1, 'kJ/kg')")
    assert r"{q}_{ 2\to{}3 }" in text
    assert r"{q}_{ {\mathrm{comp}} }" in text


def test_showcalc_writes_net_as_a_sum_with_zeros():
    setup("thermo", quiet=True)
    namespace, text = run(
        "w[1,2] = Quantity(-250, 'kJ/kg')\n"
        "w[3,4] = Quantity(600, 'kJ/kg')\n"
        "w_net = w.net(1, 2, 3, 4)")
    assert r"{w}_{ 1\to{}2 } + {w}_{ 2\to{}3 } + {w}_{ 3\to{}4 } + {w}_{ 4\to{}1 }" in text
    assert r"+ 0 +" in text
    assert namespace["w_net"] == kJ_kg(350)


def test_showcalc_writes_a_path_as_text_with_its_process():
    setup("thermo", quiet=True)
    namespace, text = run("kj.processes[1,2,'path'] = 'isentropic'\nkj.processes['2s',3,'path'] = 'isobaric'")
    assert r"{\mathrm{path}}_{ 1\to{}2 } &=  \text{isentropic}" in text
    assert r"\to{}3 } &=  \text{isobaric}" in text
    assert "processes" not in text.split("&=")[0]
    assert kilojoule.processes[1, 2, "path"] == "isentropic"


def test_showcalc_net_keeps_an_unknown_entry():
    setup("thermo", quiet=True)
    namespace, text = run(
        "q[1,2] = Quantity(100, 'kJ/kg')\n"
        "q[2,3] = c_v_x*Quantity(10, 'K')\n"
        "q_net = q.net(1, 2, 3)")
    assert "q_net" not in namespace  # an unknown, as q[2,3] is
    assert r"depends on ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu { q }_{ 2\to{}3 }}}}$" in text


def test_showcalc_reading_a_missing_process_gives_an_unknown():
    setup("thermo", quiet=True)
    namespace, text = run("y_1 = q[3,1]")
    assert r"{ q }_{ 3\to{}1 }}}}$ isn't in the table" in text


def test_an_undefined_name_with_two_states_adds_a_process_column():
    setup("thermo", quiet=True)
    namespace, text = run("Qdot_loss[2,3] = Quantity(5, 'kW')\ncp_x[1] = Quantity(4, 'kJ/kg/K')")
    assert isinstance(namespace["Qdot_loss"], ProcessColumn)
    assert kilojoule.processes.columns["Qdot_loss"][2, 3] == Quantity(5, "kW")
    assert "adds a column" in text and "to `kj.processes`" in text
    assert "kj.processes.add_property('Qdot_loss', units='kW')" in text
    assert "cp_x" in kilojoule.states.columns and "cp_x" not in kilojoule.processes.columns
    setup("thermo", quiet=True)  # takes the added columns away again
    assert "Qdot_loss" not in kilojoule.processes.columns


def test_an_unknown_process_entry_is_named_with_its_states():
    _, processes = table()
    cell = unknowns.Cell(processes.columns["q"], (2, 3))
    assert cell == "q[2,3]" and cell.state == "2-3"
    assert unknowns.table_cell(processes, (2, 3, "q")) == "q[2,3]"
    assert unknowns.table_cell(processes, ("comp", "q")) == "q[comp]"


# --------------------------------------------------------------- plots


@pytest.fixture
def air_cycle():
    setup("thermo", T="K", quiet=True)
    air = idealgas.Properties("Air")
    T, p, s, v = kilojoule.T, kilojoule.p, kilojoule.s, kilojoule.v
    T[1], p[1] = Quantity(300, "K"), Quantity(100, "kPa")
    s[1], v[1] = air.s(T[1], p[1]), air.v(T[1], p[1])
    v[2] = v[1] / 8
    s[2] = s[1]
    T[2], p[2] = air.T(s=s[2], v=v[2]), air.p(s=s[2], v=v[2])
    T[3] = Quantity(1500, "K")
    v[3] = v[2]
    p[3], s[3] = air.p(T=T[3], v=v[3]), air.s(T=T[3], v=v[3])
    return air


def test_a_plot_draws_a_process_along_its_path(air_cycle, monkeypatch):
    pv = air_cycle.pv_diagram()
    drawn = []
    monkeypatch.setattr(type(pv), "plot_iso_line",
                        lambda self, symbol, *args, **kwargs: drawn.append(symbol) or [])
    kilojoule.processes[2, 3, "path"] = "isothermal"  # what the plot is told
    pv.plot_process(kilojoule.processes[2, 3], arrow=False)
    assert drawn == ["T"]


def test_a_plot_infers_an_isentropic_process_from_its_states(air_cycle, monkeypatch):
    pv = air_cycle.pv_diagram()
    drawn = []
    monkeypatch.setattr(type(pv), "plot_iso_line",
                        lambda self, symbol, *args, **kwargs: drawn.append(symbol) or [])
    kilojoule.processes.add(1, 2)
    pv.plot_process(kilojoule.processes[1, 2], arrow=False)  # s[2] = s[1]
    pv.plot_process(kilojoule.states[1], kilojoule.states[2], arrow=False)
    assert drawn == ["s", "s"]


def test_a_plot_takes_a_process_or_two_states():
    pv = idealgas.Properties("Air").pv_diagram()
    kilojoule.processes.add(1, 2)
    with pytest.raises(TypeError, match="a process, or its first and last states"):
        pv.plot_process(kilojoule.processes[1, 2], kilojoule.states[2])


def test_a_standalone_process_table_knows_its_columns_units():
    _, processes = table()
    assert processes.columns["q"].units == "kJ/kg"
    processes[1, 2, "Qdot_in"] = Quantity(2, "kW")
    assert processes.columns["Qdot_in"].units == "kW"


def test_an_undefined_name_like_a_process_column_takes_its_units():
    setup("thermo", units="USCS", quiet=True)
    assert unknowns.units_from_name("q_in")[0] == "Btu/lb"
    assert unknowns.units_from_name("Qdot_out")[0] == "Btu/s"
    assert unknowns.units_from_name("Wdot_net")[0] == "hp"
    setup("heat transfer", quiet=True)  # q there is a heat transfer rate
    assert unknowns.units_from_name("q_conv")[0] is None


def test_the_pdf_export_keeps_a_process_label_as_math():
    from kilojoule.export._pdf import html_table_to_latex

    _, processes = table()
    processes[1, 2, "q"] = kJ_kg(10)
    processes["comp", "q"] = kJ_kg(-3)
    latex = html_table_to_latex(processes.display(show=False))
    assert r"$1 \to 2$ & 10" in latex and "comp & -3" in latex
    assert r"\captionof{table}{Processes}" in latex


def test_summary_shows_a_name_that_is_still_a_column_as_undefined():
    setup("fluids", quiet=True)
    namespace = star()  # Wdot is the processes column, not yet a value
    text = str(Summary(["Wdot"], namespace=namespace, show=False))
    assert "ProcessColumn" not in text
    assert r"{ \dot{W} }&={ Wdot }" in text  # as an undefined name is shown


def test_check_solutions_of_a_name_that_is_still_a_column_shows_no_value(tmp_path):
    from kilojoule.solution_hash import check_solution

    setup("fluids", quiet=True)
    namespace = star()
    body, _ = check_solution("Wdot", namespace=namespace, filename=str(tmp_path / "none.json"),
                             single_check=False)
    assert "??" in body and "ProcessColumn" not in body


# ---------------------------------------------- differences


@pytest.fixture
def air_states():
    setup("thermo", T="degC", quiet=True)
    air = idealgas.Properties("Air")
    for state, T_K, p_kPa in [(1, 300, 100), (2, 600, 800), (3, 1500, 800)]:
        kilojoule.T[state] = Quantity(T_K, "K")
        kilojoule.p[state] = Quantity(p_kPa, "kPa")
        kilojoule.states.fix(state, air)
    return air


def test_star_import_gives_the_difference_columns():
    from kilojoule._setup import DIFFERENCE_COLUMNS
    from kilojoule.organization import DifferenceColumn

    names = star()
    assert set(DIFFERENCE_COLUMNS) <= set(kilojoule.symbols.__all__)
    for name in DIFFERENCE_COLUMNS:
        assert names[name] is kilojoule.processes.dict[name], name
        assert isinstance(names[name], DifferenceColumn)
    assert "Delta_x" not in DIFFERENCE_COLUMNS and "Delta_phase" not in DIFFERENCE_COLUMNS
    for name in ("Delta_M", "Delta_R", "Delta_c_v", "Delta_c_p"):
        assert name not in DIFFERENCE_COLUMNS and name not in kilojoule.symbols.__all__
        assert name not in kilojoule.processes.dict


def test_constants_have_no_difference_column(air_states):
    kilojoule.processes.add(1, 2)
    assert kilojoule.states[1]["c_p"] is not None
    shown = kilojoule.processes.to_dict()
    assert "Delta_h" in shown
    for name in ("Delta_M", "Delta_R", "Delta_c_v", "Delta_c_p"):
        assert name not in shown
        assert name not in kilojoule.processes.dict


def test_differences_are_filled_in_for_the_tables_processes(air_states):
    h, T, s = kilojoule.h, kilojoule.T, kilojoule.s
    kilojoule.w[1, 2] = h[1] - h[2]
    kilojoule.processes.add(2, 3)
    assert kilojoule.Delta_h[1, 2] == h[2] - h[1]
    assert kilojoule.Delta_s[2, 3] == s[3] - s[2]
    assert kilojoule.Delta_p[2, 3].magnitude == pytest.approx(0)
    columns = list(kilojoule.processes.to_pandas(plainstr=True).columns)
    assert columns[0].startswith("w") and any(c.startswith("Delta_h") for c in columns)
    assert not any(c.startswith(("Delta_x", "Delta_phase")) for c in columns)
    assert list(kilojoule.Delta_h.states) == ["1-2", "2-3"]
    assert kilojoule.processes[1, 2]["Delta_h"] == h[2] - h[1]


def test_the_columns_are_read_with_the_differences_filled_in(air_states):
    kilojoule.w[1, 2] = kilojoule.h[1] - kilojoule.h[2]
    assert "Delta_h" in kilojoule.processes.columns  # with nothing else having read the table first
    assert "Delta_h" in kilojoule.processes.properties


def test_a_difference_follows_its_states(air_states):
    kilojoule.processes.add(1, 2)
    before = kilojoule.Delta_T[1, 2]
    kilojoule.T[2] = Quantity(700, "K")
    assert kilojoule.Delta_T[1, 2] != before
    assert kilojoule.Delta_T[1, 2] == Quantity(400, "delta_degC")
    del kilojoule.T[2]
    assert (1, 2) not in kilojoule.Delta_T


def test_a_temperature_difference_is_in_delta_degrees(air_states):
    kilojoule.processes.add(1, 2)
    assert str(kilojoule.Delta_T.units) == "delta_degC"
    setup("thermo", T="K", quiet=True)
    assert str(kilojoule.Delta_T.units) == "K"
    setup("thermo", units="USCS", T="degF", quiet=True)
    assert str(kilojoule.Delta_T.units) == "delta_degF"


def test_a_difference_without_a_process_is_read_but_not_shown(air_states):
    assert kilojoule.Delta_h[1, 3] == kilojoule.h[3] - kilojoule.h[1]
    assert len(kilojoule.processes) == 0


def test_a_difference_set_by_hand_holds_until_the_states_have_it(air_states):
    Delta_u, u = kilojoule.Delta_u, kilojoule.u
    Delta_u[3, 4] = Quantity(-100, "kJ/kg")
    assert Delta_u[3, 4] == Quantity(-100, "kJ/kg") and (3, 4) in kilojoule.processes
    u[4] = u[3] + Quantity(-50, "kJ/kg_a")
    assert Delta_u[3, 4] == Quantity(-50, "kJ/kg_a")  # the states' difference replaces it


def test_thermo_and_humid_air_fill_in_differences():
    setup("humid air", quiet=True)
    kilojoule.T[1], kilojoule.T[2] = Quantity(20, "degC"), Quantity(30, "degC")
    kilojoule.processes.add(1, 2)
    assert kilojoule.Delta_T[1, 2] == Quantity(10, "delta_degC")
    setup("fluids", quiet=True)
    kilojoule.T[1], kilojoule.T[2] = Quantity(20, "degC"), Quantity(30, "degC")
    kilojoule.processes.add(1, 2)
    assert (1, 2) not in kilojoule.Delta_T
    assert not any(name.startswith("Delta_") for name in kilojoule.processes.columns)


def test_a_new_states_column_gets_a_difference(air_states):
    kilojoule.states.add_property("Alt", "m")
    kilojoule.states[1, "Alt"] = Quantity(0, "m")
    kilojoule.states[2, "Alt"] = Quantity(100, "m")
    kilojoule.processes.add(1, 2)
    kilojoule.processes.refresh()
    assert kilojoule.processes.columns["Delta_Alt"][1, 2] == Quantity(100, "m")
    del kilojoule.states.dict["Alt"]
    kilojoule.states._shown.remove("Alt")
    del kilojoule.processes.dict["Delta_Alt"]
    kilojoule.processes._shown.remove("Delta_Alt")


def test_showcalc_reads_a_difference_from_the_states():
    setup("thermo", T="K", quiet=True)
    namespace, text = run(
        "T[1] = Quantity(300, 'K')\n"
        "T[2] = Quantity(500, 'K')\n"
        "y_1 = Delta_T[1, 2]\n"
        "y_2 = Delta_T[2, 3]")
    assert r"{\Delta{}T}_{ 1\to{}2 }" in text
    assert namespace["y_1"] == Quantity(200, "K")
    assert r"{ \Delta{}T }_{ 2\to{}3 }}}}$ isn't in the table" in text


# ------------------------------- several inlets and outlets


def close(value, expected):
    """Whether two Quantities agree, in the expected one's units"""
    return value.to(expected.units).magnitude == pytest.approx(expected.magnitude)


def kg(value):
    return Quantity(value, "kg")


def kg_s(value):
    return Quantity(value, "kg/s")


@pytest.fixture
def water_mixing():
    """A mixing chamber: water at 20 °C and steam at 150 °C, 200 kPa"""
    setup("thermo", quiet=True)
    water = kilojoule.realfluid.Properties("water")
    for state, T_C, mdot in [(1, 20, 2), (2, 150, 0.5), (3, 60, 2.5)]:
        kilojoule.T[state] = Quantity(T_C, "degC").to("K")
        kilojoule.p[state] = Quantity(200, "kPa")
        kilojoule.mdot[state] = kg_s(mdot)
        kilojoule.states.fix(state, water)
    kilojoule.processes.add("mix", [1, 2], 3)
    return water


def test_a_process_takes_lists_of_inlets_and_outlets():
    processes = kilojoule.processes
    mix = processes.add("mix", [1, 2], 3)
    assert (mix.inlets, mix.outlets) == (("1", "2"), ("3",))
    assert processes.streams("mix") == (("1", "2"), ("3",))
    assert processes.state_ids("mix") is None and mix.state_ids is None
    hx = processes.add("hx", [1, 3], [2, 4])
    assert hx.outlets == ("2", "4")
    assert processes.streams((2, 3)) == (("2",), ("3",))
    assert processes.state_ids("comp") is None and processes.add("comp", [5], [6]).state_ids == ("5", "6")
    assert {"mix", "hx", "comp"} <= set(processes.rows)


@pytest.mark.parametrize("call, error, match", [
    (lambda add: add([1, 2], 3), TypeError, "needs a name"),
    (lambda add: add("mix", [1, 2]), TypeError, "outlets too"),
    (lambda add: add("mix", [1, 3], 3), ValueError, "an inlet and an outlet"),
    (lambda add: add("mix", [1, 1], 3), ValueError, "different states"),
    (lambda add: add("mix", [], 3), ValueError, "at least one inlet"),
    (lambda add: add("mix", [1, 2], 3, path="isobaric"), ValueError, "a path is for one stream"),
])
def test_a_process_with_streams_that_dont_fit_raises_and_isnt_added(call, error, match):
    with pytest.raises(error, match=match):
        call(kilojoule.processes.add)
    assert "mix" not in kilojoule.processes.rows


def test_a_multi_stream_process_has_no_first_and_last_state():
    mix = kilojoule.processes.add("mix", [1, 2], 3)
    with pytest.raises(KeyError, match="one stream in and one out"):
        mix.begin


def test_the_flow_columns_are_bound_by_the_star_import():
    from kilojoule._setup import FLOW_COLUMNS
    from kilojoule.organization import FlowColumn

    names = star()
    assert set(FLOW_COLUMNS) <= set(kilojoule.symbols.__all__)
    for name in FLOW_COLUMNS:
        assert isinstance(names[name], FlowColumn) and names[name] is kilojoule.processes.dict[name]


def test_flow_columns_units():
    processes = kilojoule.processes
    units = {name: processes.dict[name].units
             for name in ("Delta_U", "Delta_S", "Delta_Hdot", "Delta_Sdot", "H_in", "Hdot_out")}
    assert units == {"Delta_U": "kJ", "Delta_S": "kJ/K", "Delta_Hdot": "kW", "Delta_Sdot": "kW/K",
                     "H_in": "kJ", "Hdot_out": "kW"}
    configure_processes(processes, "thermo", "USCS", "degR")
    assert processes.dict["Delta_S"].units == "Btu/degR"


def test_a_change_is_weighted_by_each_states_own_amount(air_states):
    m = kilojoule.m
    m[1], m[2] = kg(2), kg(2)
    u, s = kilojoule.u, kilojoule.s
    assert close(kilojoule.Delta_U[1, 2], (m[2] * u[2] - m[1] * u[1]).to("kJ"))
    assert close(kilojoule.Delta_S[1, 2], (m[2] * s[2] - m[1] * s[1]).to("kJ/K"))
    # a tank filling: each state's own mass
    m[2] = kg(5)
    assert close(kilojoule.Delta_U[1, 2], (kg(5) * u[2] - kg(2) * u[1]).to("kJ"))
    assert "Delta_U" in kilojoule.processes.columns


def test_a_change_needs_every_states_amount(air_states):
    kilojoule.m[1] = kg(2)
    assert (1, 2) not in kilojoule.Delta_U
    with pytest.raises(KeyError):
        kilojoule.Delta_U[1, 2]


def test_gibbs_is_h_minus_T_s_for_a_state_with_no_g():
    setup("thermo", T="degC", quiet=True)
    namespace, _ = run(
        "T[1] = Quantity(300, 'K')\nT[2] = Quantity(400, 'K')\nm[1] = Quantity(1, 'kg')\n"
        "m[2] = Quantity(1, 'kg')\nh[1] = Quantity(300, 'kJ/kg')\nh[2] = Quantity(400, 'kJ/kg')\n"
        "s[1] = Quantity(1.7, 'kJ/kg/K')\ns[2] = Quantity(2, 'kJ/kg/K')\nq[1, 2] = Quantity(1, 'kJ/kg')")
    # g = 300 - 300(1.7) = -210 and 400 - 400(2) = -400, with T absolute though shown in °C
    assert close(kilojoule.Delta_G[1, 2], Quantity(-190, "kJ"))
    kilojoule.g[1] = Quantity(-200, "kJ/kg")  # a state's own g wins
    assert close(kilojoule.Delta_G[1, 2], Quantity(-200, "kJ"))
    assert (1, 2) not in kilojoule.Delta_Gdot  # no mdot


def test_a_mixing_chamber_sums_its_streams(water_mixing):
    mdot, h, s = kilojoule.mdot, kilojoule.h, kilojoule.s
    H_in = (mdot[1] * h[1] + mdot[2] * h[2]).to("kW")
    H_out = (mdot[3] * h[3]).to("kW")
    assert close(kilojoule.Hdot_in["mix"], H_in)
    assert close(kilojoule.Hdot_out["mix"], H_out)
    assert close(kilojoule.Delta_Hdot["mix"], H_out - H_in)
    assert close(kilojoule.Delta_Sdot["mix"], 
        (mdot[3] * s[3] - mdot[1] * s[1] - mdot[2] * s[2]).to("kW/K"))
    # amounts add over the streams; per-amount changes don't
    assert kilojoule.Delta_mdot["mix"].magnitude == pytest.approx(0)
    assert "mix" not in kilojoule.Delta_h and "mix" not in kilojoule.Delta_T
    assert (close(kilojoule.Delta_Vdot["mix"], 
        (mdot[3] * kilojoule.v[3] - mdot[1] * kilojoule.v[1] - mdot[2] * kilojoule.v[2]).to("m^3/s")))


def test_a_heat_exchanger_has_two_streams(water_mixing):
    for state, T_C in [(4, 90), (5, 40)]:
        kilojoule.T[state] = Quantity(T_C, "degC").to("K")
        kilojoule.p[state] = Quantity(200, "kPa")
        kilojoule.mdot[state] = kg_s(1)
        kilojoule.states.fix(state, water_mixing)
    kilojoule.processes.add("hx", [3, 4], [1, 5])
    mdot, h = kilojoule.mdot, kilojoule.h
    expected = (mdot[1] * h[1] + mdot[5] * h[5] - mdot[3] * h[3] - mdot[4] * h[4]).to("kW")
    assert close(kilojoule.Delta_Hdot["hx"], expected)


def test_the_sums_show_once_used_and_the_changes_once_filled(water_mixing):
    processes = kilojoule.processes
    processes.display  # noqa: B018
    str(processes)
    assert "Delta_Hdot" in processes.columns
    assert "Hdot_in" not in processes.columns
    kilojoule.Hdot_in["mix"]
    assert "Hdot_in" in processes.columns and "Hdot_out" not in processes.columns


def test_a_mole_amount_weights_through_the_molar_mass():
    from kilojoule.mixtures import Mixture

    setup("thermo", quiet=True)
    gas = idealgas.Properties(Mixture({"CO2": 1, "N2": 3}, abbreviation="P"))
    for state, T_K in [("a", 300), ("b", 800)]:
        kilojoule.T[state], kilojoule.p[state] = Quantity(T_K, "K"), Quantity(100, "kPa")
        kilojoule.N[state] = Quantity(4, "kmol")
        kilojoule.states.fix(state, gas)
    kilojoule.processes.add("heater", "a", "b")
    expected = Quantity(4, "kmol") * (gas.h_molar(T=Quantity(800, "K")) - gas.h_molar(T=Quantity(300, "K")))
    assert close(kilojoule.Delta_H["heater"], expected.to("kJ"))
    kilojoule.substances._DECLARED.clear()


def test_humid_air_values_are_weighted_by_dry_air():
    from kilojoule.organization import weighted

    states = kilojoule.states
    kilojoule.m_a[1] = Quantity(2, "kg_dry_air")
    kilojoule.m[1] = kg(2.02)
    value = weighted(states, "1", Quantity(50, "kJ/kg_dry_air"), "amount", "kJ")
    assert close(value, Quantity(100, "kJ"))
    assert weighted(states, "1", Quantity(50, "kJ/kg_dry_air"), "rate", "kW") is None


def test_vol_is_m_times_v_for_a_state_without_one(air_states):
    kilojoule.m[1], kilojoule.m[2] = kg(2), kg(2)
    v = kilojoule.v
    assert close(kilojoule.Delta_Vol[1, 2], (kg(2) * (v[2] - v[1])).to("m^3"))
    kilojoule.Vol[2] = Quantity(1, "m^3")
    assert close(kilojoule.Delta_Vol[1, 2], Quantity(1, "m^3") - (kg(2) * v[1]).to("m^3"))


def test_showcalc_writes_the_sums():
    setup("thermo", quiet=True)
    namespace, text = run(
        "kj.processes.add('mix', [1, 2], 3)\n"
        "Qdot_loss = Hdot_out['mix'] - Hdot_in['mix']")
    assert r"\dot{H}_{\mathrm{out}}" in text and r"\mathrm{mix}" in text


def test_a_humid_air_mixing_chamber_is_weighted_by_dry_air():
    setup("humid air", quiet=True)
    air = kilojoule.humidair.Properties()
    T, p, mdot_a, h, s, omega = (kilojoule.T, kilojoule.p, kilojoule.mdot_a, kilojoule.h,
                                 kilojoule.s, kilojoule.omega)
    for state, T_C, rel_hum, flow in [(1, 10, 0.4, 1), (2, 30, 0.6, 2)]:
        T[state], p[state] = Quantity(T_C, "degC"), Quantity(101.325, "kPa")
        kilojoule.rel_hum[state], mdot_a[state] = rel_hum, Quantity(flow, "kg_dry_air/s")
        kilojoule.states.fix(state, air)
    mdot_a[3], p[3] = mdot_a[1] + mdot_a[2], Quantity(101.325, "kPa")
    omega[3] = (mdot_a[1] * omega[1] + mdot_a[2] * omega[2]) / mdot_a[3]
    h[3] = (mdot_a[1] * h[1] + mdot_a[2] * h[2]) / mdot_a[3]
    kilojoule.states.fix(3, air)
    kilojoule.processes.add("mix", [1, 2], 3)
    assert close(kilojoule.Hdot_in["mix"], (mdot_a[1] * h[1] + mdot_a[2] * h[2]).to("kW"))
    assert kilojoule.Delta_Hdot["mix"].to("kW").magnitude == pytest.approx(0, abs=1e-9)
    assert kilojoule.Delta_Sdot["mix"].to("kW/K").magnitude > 0  # entropy generated
    assert kilojoule.Delta_mdot_a["mix"].magnitude == pytest.approx(0)
