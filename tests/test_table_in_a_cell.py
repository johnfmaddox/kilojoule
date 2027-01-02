"""A table of states or processes at the end of a cell: shown as its table, in the notebook and in a PDF"""

import json

import pytest
from IPython.core.formatters import DisplayFormatter

import kilojoule as kj
from kilojoule import Quantity, setup
from kilojoule.display import Calculations
from kilojoule.export._pdf import fix_notebook_tables
from kilojoule.organization import ProcessTable, QuantityTable


@pytest.fixture(autouse=True)
def thermo():
    setup("thermo", quiet=True)
    yield
    setup("thermo", quiet=True)


def _fill():
    kj.T[1], kj.T[2] = Quantity(300, "K"), Quantity(400, "K")
    kj.q[1, 2] = Quantity(50, "kJ/kg")


def _shown(value):
    """What Jupyter puts in the cell's output"""
    data, _ = DisplayFormatter().format(value)
    return data


@pytest.mark.parametrize("name", ["states", "processes"])
def test_it_shows_as_display_does(name):
    _fill()
    table = getattr(kj, name)
    assert _shown(table)["text/html"] == table.display(show=False)
    assert _shown(table)["text/html"].count("<table") == 1


@pytest.mark.parametrize("name", ["states", "processes"])
def test_showing_it_changes_nothing_in_it(name):
    _fill()
    table = getattr(kj, name)
    table.display(show=False)
    before = table.to_pandas().to_string(), list(table.columns), table.rows
    _shown(table)
    assert (table.to_pandas().to_string(), list(table.columns), table.rows) == before


@pytest.mark.parametrize("name, rows", [("states", "states"), ("processes", "processes")])
def test_an_empty_one_is_a_line_of_text(name, rows):
    table = getattr(kj, name)
    assert _shown(table) == {"text/plain": f"<kilojoule.{type(table).__name__}: no {rows} yet>"}
    assert str(table) == f"No {rows} yet"


def test_its_name_counts_its_rows():
    table = QuantityTable({"T": "K"})
    table.dict["T"][1] = Quantity(300, "K")
    assert repr(table) == "<kilojoule.QuantityTable: 1 state>"
    table.dict["T"][2] = Quantity(300, "K")
    assert repr(table) == "<kilojoule.QuantityTable: 2 states>"
    assert repr(ProcessTable()) == "<kilojoule.ProcessTable: no processes yet>"


def _calculated(source):
    return Calculations(namespace={"kj": kj}, input_string=source).cell_output


def test_a_line_of_a_calculation_shows_it_too():
    assert "No states yet" in _calculated("kj.states")
    _fill()
    assert _calculated("kj.states").count("<table") == 1


def test_a_pdf_has_the_table(tmp_path):
    def cell(value):
        return {"cell_type": "code", "metadata": {}, "source": "kj.states", "execution_count": 1, "outputs": [
            {"output_type": "execute_result", "execution_count": 1, "metadata": {}, "data": _shown(value)}]}

    empty = cell(kj.states)
    _fill()
    notebook = {"cells": [cell(kj.states), empty], "metadata": {}, "nbformat": 4, "nbformat_minor": 4}
    (tmp_path / "in.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    fix_notebook_tables(tmp_path / "in.ipynb", tmp_path / "out.ipynb")
    cells = json.loads((tmp_path / "out.ipynb").read_text(encoding="utf-8"))["cells"]
    latex = "".join(cells[0]["outputs"][0]["data"]["text/markdown"])
    assert r"\begin{tabular}" in latex and "<table" not in latex
    assert "text/markdown" not in cells[1]["outputs"][0]["data"]  # its line of text, and no empty table
