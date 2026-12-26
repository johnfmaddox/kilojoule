"""Collecting students' values for automatic scoring (feature 23, step 2, D138)"""

import json

import nbformat
import numpy as np
import pytest

from kilojoule.rubric import check_submissions, read_check
from kilojoule.rubric._check import COLLECT_CELL, check_path
from kilojoule.rubric._collect import MAX_ELEMENTS, MIME, collect, collected, entry_label
from kilojoule.units import Quantity


def _namespace():
    import kilojoule as kj
    from kilojoule import symbols

    namespace = {name: getattr(symbols, name) for name in symbols.__all__} if hasattr(symbols, "__all__") \
        else {name: getattr(symbols, name) for name in dir(symbols) if not name.startswith("_")}
    namespace["kj"] = kj
    return namespace


def test_collect_names_quantities_numbers_and_arrays():
    namespace = {"Wdot": Quantity(5, "kW"), "x": 3.5, "n": 4, "arr": np.array([1.0, 2.0]),
                 "flag": True, "name": "pump", "_hidden": 2.0, "f": len, "np": np}
    values = collect(namespace)["values"]
    assert set(values) == {"Wdot", "x", "n", "arr"}
    assert values["Wdot"] == {"base": 5000.0, "base_units": "kg*m**2/s**3", "units": "kW"}
    assert values["arr"]["base"] == [1.0, 2.0]


def test_collect_leaves_out_the_library_but_keeps_a_students_own_value():
    namespace = _namespace()
    assert "pi" in namespace or "g" in namespace
    values = collect(namespace)["values"]
    assert "pi" not in values
    namespace["pi"] = 3.0  # the student's own
    assert collect(namespace)["values"]["pi"]["base"] == 3.0


def test_collect_table_entries_by_the_names_code_writes():
    from kilojoule.organization import QuantityTable

    states = QuantityTable(["T", "p"], unit_system="SI_K")
    T = states.dict["T"]
    T[1] = Quantity(300, "K")
    T["2s"] = Quantity(400, "K")
    states.dict["p"][1] = Quantity(100, "kPa")
    data = collect({"T": T, "states": states})
    assert data["values"]["T[1]"]["base"] == 300.0
    assert data["values"]["T['2s']"]["base"] == 400.0
    # a column no name is bound to, by its table's name for it
    assert data["values"]["p[1]"]["base"] == 100000.0
    assert data["tables"] == {"T[1]": "T", "T['2s']": "T", "p[1]": "p"}


def test_a_process_entry_is_named_as_q_2_3():
    from kilojoule.organization import ProcessColumn

    q = ProcessColumn("q", units="kJ/kg")
    q[2, 3] = Quantity(10, "kJ/kg")
    assert entry_label("q", q, "2-3") == "q[2, 3]"
    assert collect({"q": q})["values"]["q[2, 3]"]["base"] == 10000.0


def test_a_large_array_is_recorded_by_its_shape():
    values = collect({"grid": np.zeros((MAX_ELEMENTS + 1,))})["values"]
    assert values["grid"] == {"too_large": True, "shape": [MAX_ELEMENTS + 1]}


def test_collected_shows_as_one_output():
    bundle = collected({"x": 1.5})._repr_mimebundle_()
    assert bundle[MIME]["values"]["x"]["base"] == 1.5
    assert bundle[MIME]["schema"] == 1
    assert "1 values" in bundle["text/plain"]


def _notebook(path, cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(c) for c in cells]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, path)
    return path


class FakeClient:
    """Runs nothing: gives each cell the outputs the test asks for"""

    outputs = {}
    seen = []

    def __init__(self, nb, **options):
        self.nb = nb
        self.options = options
        FakeClient.seen.append(options)

    def execute(self):
        import os
        from pathlib import Path

        folder = Path(self.options["resources"]["metadata"]["path"])
        FakeClient.files = sorted(p.name for p in folder.iterdir())
        FakeClient.notebook_env = os.environ.get("KILOJOULE_NOTEBOOK")
        for index, cell in enumerate(self.nb.cells):
            if cell.source == COLLECT_CELL:
                cell.outputs = [nbformat.v4.new_output("execute_result", data={
                    MIME: {"values": {"x": {"base": 1.0, "base_units": "", "units": ""}}, "tables": {},
                           "skipped": [], "schema": 1}}, execution_count=index)]
            else:
                cell.outputs = FakeClient.outputs.get(index, [])


@pytest.fixture
def fake(monkeypatch):
    import nbclient

    FakeClient.outputs = {}
    FakeClient.seen = []
    monkeypatch.setattr(nbclient, "NotebookClient", FakeClient)
    return FakeClient


def test_check_writes_values_and_errors(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(tmp_path)
    _notebook(tmp_path / "Submissions" / "Doe, Jane" / "Pump.ipynb", ["x = 1", "1/0", "sleep()"])
    (tmp_path / "Submissions" / "Doe, Jane" / "data.csv").write_text("1,2\n")
    fake.outputs = {1: [nbformat.v4.new_output("error", ename="ZeroDivisionError", evalue="division by zero",
                                               traceback=[])],
                    2: [nbformat.v4.new_output("error", ename="KeyboardInterrupt", evalue="", traceback=[])]}
    result = check_submissions(["Doe, Jane", "Roe, Rick"], ["Pump"], timeout=7)
    assert result.missing == [("Roe, Rick", "Pump")]
    [check] = result.written
    assert check.values == {"x": {"base": 1.0, "base_units": "", "units": ""}}
    assert [(e.cell, e.name) for e in check.errors] == [(1, "ZeroDivisionError"), (2, "Timeout")]
    assert check.errors[1].value == "stopped after 7 s"
    # run in a copy of its folder, with its files, told its own path
    assert fake.files == ["Pump.ipynb", "data.csv"]
    assert fake.notebook_env.endswith("Pump.ipynb") and "kj-check-" in fake.notebook_env
    assert fake.seen[0]["interrupt_on_timeout"] and fake.seen[0]["allow_errors"]
    saved = read_check(check_path("Checks", "Doe, Jane", "Pump"))
    assert saved.values == check.values and saved.errors == check.errors
    assert "Doe, Jane, Pump: 1 values, 2 error(s)" in result.report()


def test_check_again_only_for_a_changed_notebook(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(tmp_path)
    path = _notebook(tmp_path / "Submissions" / "1" / "Pump.ipynb", ["x = 1"])
    assert len(check_submissions([1], ["Pump"]).written) == 1
    again = check_submissions([1], ["Pump"])
    assert again.written == [] and len(again.current) == 1
    assert len(check_submissions([1], ["Pump"], again=True).written) == 1
    _notebook(path, ["x = 2"])
    assert len(check_submissions([1], ["Pump"]).written) == 1


def test_a_shared_folder_isnt_copied(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(tmp_path)
    _notebook(tmp_path / "Submissions" / "Doe, Jane-Pump.ipynb", ["x = 1"])
    (tmp_path / "Submissions" / "Roe, Rick-notes.txt").write_text("someone else's")
    check_submissions(["Doe, Jane"], ["Pump"], notebook="Submissions/{student}-{problem}.ipynb")
    assert fake.files == ["Doe, Jane-Pump.ipynb"]


def test_a_problem_folder_gives_its_name_and_student_files(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(tmp_path)
    problem = tmp_path / "Pump"
    _notebook(problem / "Pump.ipynb", ["x = 1"])
    (problem / "Instructor").mkdir()
    (problem / "Student").mkdir()
    (problem / "Student" / "pump-curve.csv").write_text("1,2\n")
    (problem / "Student" / ".solution_hashes").write_text("{}")
    _notebook(tmp_path / "Submissions" / "Doe, Jane" / "Pump.ipynb", ["x = 1"])
    result = check_submissions(["Doe, Jane"], [problem])
    assert result.written[0].problem == "Pump"
    assert fake.files == [".solution_hashes", "Pump.ipynb", "pump-curve.csv"]


def test_export_cells_arent_run(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(tmp_path)
    _notebook(tmp_path / "Submissions" / "1" / "Pump.ipynb",
              ["x = 1", "from kilojoule.export import export_html\nexport_html(handwork='Hand.pdf')"])
    [check] = check_submissions([1], ["Pump"]).written
    assert check.skipped_cells == [1]
    assert read_check(check.path).skipped_cells == [1]


def test_a_kernel_that_wont_start_is_reported(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(tmp_path)
    _notebook(tmp_path / "Submissions" / "1" / "Pump.ipynb", ["x = 1"])

    def broken(self):
        raise RuntimeError("No such kernel named nope")

    monkeypatch.setattr(FakeClient, "execute", broken)
    result = check_submissions([1], ["Pump"], kernel_name="nope")
    assert result.written[0].failed == "RuntimeError: No such kernel named nope"
    assert "FAILED" in result.report()
    data = json.loads(check_path("Checks", 1, "Pump").read_text(encoding="utf-8"))
    assert data["failed"] and data["values"] == {}


def test_check_path_is_safe_on_windows():
    assert check_path("Checks", "Doe, Jane", "HW1/P2").name == "Doe, Jane-HW1_P2.json"


def test_a_real_run(tmp_path, monkeypatch):
    """One notebook in a real kernel: the values after an error are there"""
    pytest.importorskip("ipykernel")
    import kilojoule
    from pathlib import Path

    monkeypatch.setenv("PYTHONPATH", str(Path(kilojoule.__file__).resolve().parents[1]))
    monkeypatch.chdir(tmp_path)
    _notebook(tmp_path / "Submissions" / "Doe, Jane" / "Pump.ipynb", [
        "from kilojoule.units import Quantity\nWdot = Quantity(5, 'kW')",
        "1/0",
        "eta = 0.8\nWdot_in = Wdot/eta",
    ])
    result = check_submissions(["Doe, Jane"], ["Pump"], timeout=60)
    [check] = result.written
    assert not check.failed, check.failed
    assert check.values["Wdot_in"]["base"] == pytest.approx(6250.0)
    assert check.values["Wdot_in"]["units"] == "kW"
    assert [e.name for e in check.errors] == ["ZeroDivisionError"]
