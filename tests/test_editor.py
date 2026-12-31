# -*- coding: utf-8 -*-
"""Tests for kilojoule.editor, what the VS Code extension asks: reading a
notebook's setup, finding formulas, the snippets it inserts, and the
line-by-line server"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import kilojoule
from kilojoule import editor, formulas, params
from kilojoule.formulas._sets import library


@pytest.fixture
def session(monkeypatch, tmp_path, setup_undone, restore_formula_library):
    """A session whose changes of folder and settings are undone"""
    folder = os.getcwd()
    yield editor.Session()
    os.chdir(folder)
    restore_formula_library()


def ask(session, method, **given):
    reply = editor.answer(session, json.dumps({"id": 7, "method": method, "params": given}))
    assert reply["id"] == 7
    assert "error" not in reply, reply
    json.dumps(reply)
    return reply["result"]


# ------------------------------------------------------- a notebook's cells


@pytest.mark.parametrize("cells, prefix, setup", [
    (["import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('thermo', T='degC')"],
     "kj.formulas", (("thermo",), {"T": "degC"})),
    (["from kilojoule import *", "%matplotlib inline\nsetup('fluids')"], "formulas", (("fluids",), {})),
    (["import kilojoule"], "kilojoule.formulas", None),
    (["import kilojoule as kj", "kj.setup(profile=name)"], "kj.formulas", None),  # known only when it runs
    (["import kilojoule as kj", "def broken(:", "other.setup('x')"], "kj.formulas", None),
    (["import numpy as np\nsetup('mine')"], None, None),
    ([], None, None),
])
def test_a_notebooks_cells_say_how_it_reaches_the_library(cells, prefix, setup):
    assert editor.read_cells(cells) == (prefix, setup)


def test_the_context_takes_the_courses_textbook_and_formulas(session, tmp_path):
    (tmp_path / "kilojoule.toml").write_text('[profiles.mine]\npreset = "heat transfer"\ntextbook = "bergman7"\n')
    (tmp_path / "formulas").mkdir()
    (tmp_path / "formulas" / "my_law.toml").write_text(
        'schema = 1\nname = "My law"\nkind = "law"\nequation = "a = b*c"\noutput = "a"\n'
        '[symbols]\na = {description = "a"}\nb = {description = "b"}\nc = {description = "c"}\n')
    cells = ['import kilojoule as kj\nkj.setup(profile="mine")']
    reply = ask(session, "context", folder=str(tmp_path), cells=cells)
    assert reply == {"changed": True, "prefix": "kj.formulas", "imported": True, "messages": []}
    assert params["formulas.textbooks"] == ["bergman7"] or "bergman7" in params["formulas.textbooks"]
    assert "My law" in [f["name"] for f in ask(session, "formulas.find", text="my law")["formulas"]]
    assert ask(session, "context", folder=str(tmp_path), cells=cells)["changed"] is False


def test_a_setup_that_fails_is_reported_not_raised(session, tmp_path):
    cells = ['import kilojoule as kj\nkj.setup("nonsense")']
    reply = ask(session, "context", folder=str(tmp_path), cells=cells)
    assert len(reply["messages"]) == 1 and "nonsense" in reply["messages"][0]


# ------------------------------------------------------- finding and showing


def test_finding_gives_what_search_gives_and_what_to_narrow_by(session):
    reply = ask(session, "formulas.find", text="nusselt cylinder", applies_to={"flow": "external"},
                given=[{"name": "Re_D", "value": "2e4", "units": ""}])
    assert [f["id"] for f in reply["formulas"]] == formulas.search("nusselt cylinder", flow="external", Re_D=2e4).ids
    assert reply["code"] == 'kj.formulas.search("nusselt cylinder", flow="external", Re_D=20000)'
    assert reply["given"] == [{"name": "Re_D", "text": "Re_D = 20000"}]
    flow = next(c for c in reply["choices"] if c["key"] == "flow")
    assert flow["chosen"] == "external" and flow["any"] >= len(reply["formulas"])


def test_a_choice_or_value_that_cannot_be_is_a_message(session):
    reply = ask(session, "formulas.find", applies_to={"flow": "sideways"},
                given=[{"name": "D", "value": "2", "units": "kg"}, {"name": "Re_D", "value": "2e"}])
    assert len(reply["messages"]) == 3 and reply["given"] == []
    assert len(reply["formulas"]) == reply["total"]


def test_showing_a_formula_gives_its_figures_and_links(session):
    reply = ask(session, "formulas.show", id="heat_transfer.churchill_chu_horizontal_cylinder")
    assert "$$\n\\begin{aligned}" in reply["head"] and ".template()" not in reply["tail"]
    assert reply["figures"][0]["src"].startswith("data:image/svg+xml;base64,")
    assert "heat_transfer.morgan" in reply["links"].values()
    assert reply["output"] == "Nubar_D" and "Ra_D" in reply["targets"]


# ------------------------------------------------------- what it inserts


def test_a_call_is_filled_in_with_the_symbols_names(session):
    reply = ask(session, "formulas.call", id="heat_transfer.dittus_boelter", comments=False, magic=True)
    name = formulas.dittus_boelter.output
    assert reply["snippet"].startswith("%%kilojoule\n${1:" + name + "} = kj.formulas.dittus_boelter(")
    assert '|...,"heating","cooling"|}' in reply["snippet"]  # an option isn't chosen by accident
    assert "process=..." in reply["text"]
    chosen = ask(session, "formulas.call", id="heat_transfer.dittus_boelter", comments=False,
                 options={"process": "cooling"})
    assert chosen["text"].endswith('process="cooling")')


def test_choosing_an_option_leaves_out_the_other_choices_symbols(session):
    text = ask(session, "formulas.call", id="heat_transfer.exact_series_temperature",
               options={"geometry": "sphere"})["text"]
    names = [k.arg for k in ast.parse(text).body[0].value.keywords]
    assert "r_o" in names and "L" not in names and "x" not in names
    assert "only when" not in text


def test_another_target_is_found_with_evaluate(session):
    text = ask(session, "formulas.call", id="heat_transfer.dittus_boelter", target="Re_D", comments=False)["text"]
    assert text.startswith('Re_D = kj.formulas.dittus_boelter.evaluate("Re_D", ')


def test_every_formula_gives_a_call_that_is_python(session):
    for id in formulas.ids():
        for comments in (True, False):
            reply = ask(session, "formulas.call", id=id, comments=comments)
            ast.parse(reply["text"])
            assert "${" not in reply["text"] and not reply["text"].endswith("$0")


def test_a_snippets_text_undoes_its_escapes():
    snippet = r'${1:a\}b} = f(x=${2|...,"p\, q","r"|})  # costs \$5 \\ more$0'
    assert editor.snippet_text(snippet) == r'a}b = f(x=...)  # costs $5 \ more'


def test_a_template_with_options_chosen():
    f = formulas.exact_series_temperature
    assert 'geometry="cylinder",' in f.template(geometry="cylinder")
    assert " L=..." not in f.template(geometry="cylinder")
    with pytest.raises(ValueError, match="geometry is one of"):
        f.template(geometry="cube")
    with pytest.raises(TypeError, match="a template takes a value for an option"):
        f.template(Bi=1)


# ------------------------------------------------------- the server


def test_a_request_that_fails_is_answered():
    session = editor.Session()
    assert "no 'nope'" in editor.answer(session, '{"id": 1, "method": "nope"}')["error"]
    assert editor.answer(session, "not json")["id"] is None
    reply = editor.answer(session, '{"id": 2, "method": "formulas.show", "params": {"id": "hilpart"}}')
    assert reply["id"] == 2 and "hilpert" in reply["error"]


def test_the_server_answers_a_line_with_a_line(tmp_path):
    (tmp_path / "kilojoule").mkdir()  # a folder of the same name beside the notebook doesn't hide the package
    source = os.path.dirname(os.path.dirname(kilojoule.__file__))
    done = subprocess.run(
        [sys.executable, "-P", "-X", "utf8", "-m", "kilojoule.editor"], cwd=tmp_path, encoding="utf-8",
        input='{"id": 1, "method": "hello"}\n\n{"id": 2, "method": "nope"}\n', capture_output=True, timeout=120,
        env={**os.environ, "PYTHONPATH": source})
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[0]["result"]["protocol"] == editor.PROTOCOL


# ---------------------------------------------------------------- snippets


SETUP_CELL = "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('thermo')"


@pytest.mark.parametrize("cells, have, name", [
    ([SETUP_CELL, "import numpy as np, pandas\nfrom matplotlib import pyplot as plt"], {"kj", "np", "plt"}, "kj"),
    (["%matplotlib inline\nimport matplotlib.pyplot as plt"], {"plt"}, None),
    (["import kilojoule"], {"kj"}, "kilojoule"),
    (["from kilojoule import *", "import numpy", "import broken("], set(), None),
    (["import numpy as np\nfor x in np.arange(3):\n    "], {"np"}, None),  # not finished
])
def test_a_notebooks_imports(cells, have, name):
    assert editor.read_imports(cells) == (have, name)


def test_snippets_are_found_and_shown(session):
    found = ask(session, "snippets.find", text="t-s")
    assert [s["id"] for s in found["snippets"]] == ["cycle_diagram"]
    assert found["total"] == len(kilojoule.snippets.ids()) and found["messages"] == []
    plot = ask(session, "snippets.show", id="cycle_diagram")
    assert plot["picture"].startswith("data:image/png;base64,") and plot["output"] is None
    assert "kj.setup('thermo')" in plot["tail"] and plot["example"]
    solved = ask(session, "snippets.show", id="integrate")
    assert solved["picture"] is None and "$$" in solved["output"]
    assert solved["code"].startswith("```python\n%%kilojoule\nt = kj.Variable('min')")


def test_a_snippet_is_inserted_as_the_notebook_needs_it(session):
    alone, = ask(session, "snippets.insert", id="line_plot", cells=[SETUP_CELL])["cells"]
    assert alone["text"].startswith("import matplotlib.pyplot as plt\n\nfig, ax")
    assert "ax.plot(${1:x}.to(" in alone["snippet"]
    data, plot = ask(session, "snippets.insert", id="line_plot", cells=[SETUP_CELL], example=True)["cells"]
    assert "np.linspace" in data["text"] and plot["text"].startswith("fig, ax")
    renamed, = ask(session, "snippets.insert", id="integrate", cells=["import kilojoule as kilo"])["cells"]
    assert "t = kilo.Variable('min')" in renamed["text"] and "kj." not in renamed["snippet"]
    inside, = ask(session, "snippets.insert", id="integrate", cells=[SETUP_CELL], example=True, cursor=True)["cells"]
    assert inside["text"].startswith("Qdot_0 = ") and "%%kilojoule" not in inside["text"]


# ---------------------------------------------------------------- figures


def test_figure_parts_are_found_and_shown(session):
    found = ask(session, "figures.find", text="tube")
    assert "tube" in [p["id"] for p in found["figures"]] and found["total"] == len(kilojoule.gallery.ids())
    assert all(p["picture"].startswith("data:image/png;base64,") for p in found["figures"])
    tube = ask(session, "figures.show", id="tube")
    assert tube["code"].startswith("```python\nfs.tube(ax, (1.5, 1.5)") and not tube["whole"]
    assert ask(session, "figures.show", id="cycle")["whole"]


def test_a_part_is_inserted_whole_or_alone(session):
    whole, = ask(session, "figures.insert", id="tube", cells=[SETUP_CELL])["cells"]
    assert whole["text"].startswith("fs = kj.figures\nfs.use_style()\n\nfig, ax = fs.canvas(3, 3)\nfs.tube(")
    alone, = ask(session, "figures.insert", id="tube", cells=[SETUP_CELL, whole["text"]], whole=False)["cells"]
    assert alone["text"].startswith("fs.tube(ax, (1.5, 1.5), 2.2") and "${2:2.2}" in alone["snippet"]
    # in a block with nothing in it yet, which isn't Python until it has
    started = "from kilojoule.schemdraw import thermo\nfs = kj.figures\nwith fs.drawing() as d:\n    "
    pump, = ask(session, "figures.insert", id="pump", cells=[SETUP_CELL, started], whole=False)["cells"]
    assert pump["text"].startswith("pump = d.add(thermo.Pump()")


def test_the_settings_show_what_applies_and_where_it_is(session, tmp_path):
    file = tmp_path / "kilojoule.toml"
    file.write_text('[profiles.mine]\ntextbook = "bergman7"\n\n[profiles.mine.display]\nsignificant_figures = 4\n')
    cells = ["import kilojoule as kj\nkj.setup('heat transfer', profile='mine')"]
    ask(session, "context", folder=str(tmp_path), cells=cells)
    notebook = ask(session, "settings.show")["notebook"]
    assert (notebook["preset"], notebook["profile"]) == ("heat transfer", "mine")
    assert notebook["at"] == {"file": str(file), "line": 0}
    applied = {a["key"]: a for a in notebook["applied"]}
    assert applied["display.significant_figures"]["value"] == "4"
    assert applied["display.significant_figures"]["at"] == {"file": str(file), "line": 4}
    assert applied["formulas.textbooks"]["source"] == "profile"
    # the file is saved again: the same cells, and what they give is another
    file.write_text('[profiles.mine]\ntextbook = "bergman7"\n\n[profiles.mine.display]\nsignificant_figures = 3   \n')
    os.utime(file, (1, 1))
    assert ask(session, "context", folder=str(tmp_path), cells=cells)["changed"]
    applied = {a["key"]: a["value"] for a in ask(session, "settings.show")["notebook"]["applied"]}
    assert applied["display.significant_figures"] == "3"


def options(session):
    return {o["key"]: o for group in ask(session, "settings.show")["options"] for o in group["options"]}


def test_the_settings_to_pick_from_say_their_value_and_where_its_from(session, tmp_path):
    file = tmp_path / "kilojoule.toml"
    file.write_text('[profiles.mine]\n\n[profiles.mine.display]\nshow = "SnruU"\nindex_start = 1\n\n[profiles.mine.solver]\nenabled = true\n')
    ask(session, "context", folder=str(tmp_path), cells=[])
    assert ask(session, "settings.show")["options"] == []  # there's no setup() to write one into
    cells = ["import kilojoule as kj\nkj.setup('thermo', profile='mine', display={'numeric': 'hide'}, uncertainty={'typed': 'exact'})"]
    ask(session, "context", folder=str(tmp_path), cells=cells)
    assert [g["id"] for g in ask(session, "settings.show")["options"]] == ["show", "solver", "uncertainty"]
    offered = options(session)

    def about(key):
        return [offered[key][k] for k in ("value", "text", "source", "written")]

    assert about("solver.enabled") == [True, "in every cell", "profile", False]
    assert offered["solver.enabled"]["at"] == {"file": str(file), "line": 7}
    # what a calculation shows in letters is said in words, by the line the letters are on
    assert about("display.uncertainty") == ["result,details", "on results, and how it's calculated", "profile", False]
    assert offered["display.uncertainty"]["at"]["line"] == 3
    assert about("display.numeric") == ["hide", "hidden", "setup()", True]
    assert about("uncertainty.typed") == ["exact", "exact", "setup()", True]
    assert about("solver.time_limit") == [5.0, "5 s", "", False] and offered["solver.time_limit"]["default"] == "5 s"
    assert not any(o["waiting"] for o in offered.values())


def test_a_setting_picked_is_written_into_the_setup_line(session, tmp_path):
    cells = ["x = 1", "import kilojoule as kj\nkj.setup('thermo',\n         T='degC')  # as the course has it"]
    put = ask(session, "settings.put", cells=cells, key="display.uncertainty", value="result")
    assert put == {"cell": 1, "text": "import kilojoule as kj\nkj.setup('thermo',\n         T='degC',\n         "
                                      'display={"uncertainty": "result"})  # as the course has it'}
    cells[1] = put["text"]
    ask(session, "context", folder=str(tmp_path), cells=cells)
    assert options(session)["display.uncertainty"]["value"] == "result"
    cells[1] = ask(session, "settings.put", cells=cells, key="solver.enabled", value=True)["text"]
    cells[1] = ask(session, "settings.put", cells=cells, key="display.uncertainty", value="hide")["text"]
    assert 'display={"uncertainty": "hide"},\n         solver={"enabled": True})  # as' in cells[1]
    for key in ("display.uncertainty", "solver.enabled"):  # out again, with nothing left behind
        cells[1] = ask(session, "settings.put", cells=cells, key=key)["text"]
    assert cells[1] == "import kilojoule as kj\nkj.setup('thermo',\n         T='degC')  # as the course has it"

    def refused(cell, key="display.uncertainty", value="result"):
        return editor.respond(session, {"id": 1, "method": "settings.put", "params": {"cells": [cell], "key": key, "value": value}})["error"]

    assert "has no setup() line" in refused("x = 1") and "has no setup() line" in refused("import kilojoule as kj\nkj.setup(units=mine)")
    assert "from a variable (**)" in refused("import kilojoule as kj\nkj.setup(**mine)")
    assert "must be 'hide', or any of" in refused(cells[1], value="loud")
    assert "takes no 'units.system'" in refused(cells[1], key="units.system", value="SI")
    assert "takes no 'display.nothing'" in refused(cells[1], key="display.nothing")


def test_in_a_kernel_a_setting_waits_for_the_setup_cell_to_run_again(kernel_comm):
    saved = params._snapshot()
    try:
        kilojoule.setup("thermo", quiet=True)
        cells = ["import kilojoule as kj\nkj.setup('thermo', display={'uncertainty': 'hide'}, solver={'enabled': False})"]
        kernel_comm.ask("context", cells=cells)
        offered = {o["key"]: o for g in kernel_comm.ask("settings.show")["options"] for o in g["options"]}
        assert offered["display.uncertainty"]["text"] == "on results" and offered["display.uncertainty"]["waiting"] == "nowhere"
        assert offered["solver.enabled"]["waiting"] is None  # it's what the kernel has
        kernel_comm.ask("settings.put", cells=cells, key="display.uncertainty", value="result,details")
        assert params["display.uncertainty"] == "result"  # writing it runs nothing
    finally:
        params._restore(saved)


def test_a_settings_file_is_checked_completed_and_explained_as_it_is_written(session, tmp_path):
    path = str(tmp_path / "kilojoule.toml")
    found = ask(session, "settings.check", path=path, text="[homework]\nformat = 'word'\n")["findings"]
    assert [(f["severity"], f["start"], f["end"]) for f in found] == [("error", [1, 9], [1, 15])]
    items = ask(session, "settings.complete", path=path, text="[homework]\nformat = ", line=1, column=9)["items"]
    assert [i["label"] for i in items] == ['"html"', '"pdf"', '"both"']
    assert "html" in ask(session, "settings.hover", path=path, text="[homework]\nformat = ''", line=1, column=2)["text"]
    assert ask(session, "settings.hover", path=path, text="[homework]\n\n", line=1, column=0) is None
    text = ask(session, "settings.template")["text"]
    assert ask(session, "settings.check", path=path, text=text)["findings"] == []


def test_homework_and_the_course_folder_stand(session, tmp_path):
    import nbformat

    path = tmp_path / "Fin.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1")]), path)
    assert ask(session, "homework.show", path=str(path), handwork=None, format="html") == {
        "name": "Fin", "started": True, "check": None, "export": None, "assignment": None,
        "format": "html", "trouble": None, "turn_in": None}
    assert ask(session, "course.show", folder=str(tmp_path)) is None  # not a clone


# ------------------------------------------------- in the notebook's kernel (JupyterLab)


class _Comm:
    """A comm as the kernel hands one to its target"""

    def __init__(self):
        self.sent = []

    def on_msg(self, function):
        self.receive = function

    def send(self, data):
        self.sent.append(data)

    def ask(self, method, **given):
        self.receive({"content": {"data": {"id": len(self.sent) + 1, "method": method, "params": given}}})
        reply = self.sent[-1]
        assert reply["id"] == len(self.sent) and "error" not in reply, reply
        return reply["result"]


@pytest.fixture
def kernel_comm(monkeypatch, setup_undone):
    """The comm JupyterLab opens, after ``listen()``"""
    import comm

    targets = {}

    class Manager:
        def register_target(self, name, opened):
            targets[name] = opened

    monkeypatch.setattr(comm, "get_comm_manager", Manager)
    editor.listen()
    editor.listen()  # again changes nothing
    assert list(targets) == [editor.COMM]
    opened = _Comm()
    targets[editor.COMM](opened, {"content": {"data": {}}})
    return opened


def test_a_kernels_comm_answers_the_same_requests(kernel_comm):
    assert kernel_comm.ask("hello")["protocol"] == editor.PROTOCOL
    found = kernel_comm.ask("formulas.find", text="churchill bernstein")
    assert found["formulas"][0]["id"].endswith("churchill_bernstein")
    assert kernel_comm.ask("snippets.find", text="plot")["snippets"]
    kernel_comm.receive({"content": {"data": {"id": 9, "method": "no.such"}}})
    assert "has no 'no.such'" in kernel_comm.sent[-1]["error"]


def test_in_a_kernel_the_context_leaves_the_notebooks_setup_alone(kernel_comm, tmp_path, monkeypatch):
    # the VS Code server runs setup() and moves to the notebook's folder; a
    # kernel is the notebook's own, with its states table and settings
    saved = params._snapshot()
    try:
        kilojoule.setup("thermo", quiet=True)
        folder = os.getcwd()
        called = []
        monkeypatch.setattr(kilojoule, "setup", lambda *args, **kwargs: called.append(args))
        cells = ["import kilojoule as kj\nkj.setup('heat transfer', textbook='bergman7')"]
        first = kernel_comm.ask("context", folder=str(tmp_path), cells=cells)
        assert first == {"changed": True, "prefix": "kj.formulas", "imported": True, "messages": []}
        assert not called and os.getcwd() == folder
        assert kernel_comm.ask("context", cells=cells)["changed"] is False
        # the notebook runs its own setup(): the formulas' sources change
        params["formulas.textbooks"] = "bergman7"
        assert kernel_comm.ask("context", cells=cells)["changed"] is True
        assert kernel_comm.ask("context", cells=[]) == {
            "changed": False, "prefix": "kj.formulas", "imported": False, "messages": []}
    finally:
        params._restore(saved)


def test_in_a_kernel_the_settings_are_what_the_notebook_set_up(kernel_comm, tmp_path, monkeypatch):
    # settings.show reads the setup() line as written and the kernel's folder; nothing is set up for it
    (tmp_path / "kilojoule.toml").write_text('[profiles.lab]\npreset = "heat transfer"\ntextbook = "bergman7"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    saved = params._snapshot()
    try:
        kilojoule.setup(profile="lab", quiet=True)  # as the notebook's cell does
        called = []
        monkeypatch.setattr(kilojoule, "setup", lambda *args, **kwargs: called.append(args))
        kernel_comm.ask("context", cells=["import kilojoule as kj\nkj.setup(profile='lab')"])
        now = kernel_comm.ask("settings.show")
        assert not called
        assert [Path(f["path"]).name for f in now["files"]] == ["kilojoule.toml"]
        assert now["notebook"]["profile"] == "lab" and Path(now["notebook"]["at"]["file"]) == tmp_path / "kilojoule.toml"
        assert "formulas.textbooks" in [a["key"] for a in now["notebook"]["applied"]]
        # a notebook with no setup() line has none to show
        kernel_comm.ask("context", cells=["x = 1"])
        assert kernel_comm.ask("settings.show")["notebook"] is None
    finally:
        params._restore(saved)


def test_the_kernel_says_where_the_notebook_is(kernel_comm, tmp_path, monkeypatch):
    folder = tmp_path / "course" / "HW 1"
    folder.mkdir(parents=True)
    (folder / "hw.ipynb").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(folder)
    monkeypatch.delenv("JPY_SESSION_NAME", raising=False)
    place = kernel_comm.ask("notebook.place", path="course/HW 1/hw.ipynb")
    assert Path(place["path"]) == folder / "hw.ipynb" and Path(place["folder"]) == folder
    assert Path(place["root"]) == tmp_path
    # JupyterLab was started in the notebook's own folder
    assert Path(kernel_comm.ask("notebook.place", path="hw.ipynb")["root"]) == folder
    # by another name than the folders have: no saying which folder JupyterLab shows
    assert kernel_comm.ask("notebook.place", path="elsewhere/hw.ipynb")["root"] is None
    # a notebook that moved the kernel is where the kernel was started for it
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JPY_SESSION_NAME", str(folder / "hw.ipynb"))
    assert Path(kernel_comm.ask("notebook.place", path="course/HW 1/hw.ipynb")["path"]) == folder / "hw.ipynb"
    kernel_comm.receive({"content": {"data": {"id": 1, "method": "notebook.place", "params": {"path": "none.ipynb"}}}})
    assert "isn't in its kernel's folder" in kernel_comm.sent[-1]["error"]
    assert kernel_comm.ask("files.there", paths=[str(folder / "hw.ipynb"), str(folder / "no.pdf")]) == {"there": [True, False]}


def _run_to_the_end(comm, **run):
    import time

    number = comm.ask("run", **run)["id"]
    text = ""
    for _ in range(600):
        told = comm.ask("run.read", id=number)
        text += told["text"]
        if told["done"]:
            return text, told["code"], number
        time.sleep(0.1)
    raise AssertionError(f"still running: {text}")


@pytest.mark.skipif(sys.platform == "emscripten", reason="a browser's Python can't start another")
def test_a_kernel_runs_a_step_beside_itself_and_reads_it_back(kernel_comm, tmp_path):
    assert kernel_comm.ask("hello")["runs"] is True
    # a command line that says what's wrong and stops: a folder that's no course's
    text, code, number = _run_to_the_end(kernel_comm, module="kilojoule", args=["course", "update"], cwd=str(tmp_path))
    assert code == 1 and "isn't inside a course folder" in text and "\r" not in text
    # over and read: forgotten
    kernel_comm.receive({"content": {"data": {"id": 1, "method": "run.read", "params": {"id": number}}}})
    assert "error" in kernel_comm.sent[-1]
    # only kiloJoule's own, and of those the ones an editor has a step for
    for n, params in enumerate(({"module": "http.server"}, {"module": "kilojoule", "args": ["migrate", "--write", "x.ipynb"]},
                                {"module": "kilojoule"}), 2):
        kernel_comm.receive({"content": {"data": {"id": n, "method": "run", "params": params}}})
        assert "isn't a command line an editor starts" in kernel_comm.sent[-1]["error"]


@pytest.mark.skipif(sys.platform == "emscripten", reason="a browser's Python can't start another")
def test_a_step_that_runs_can_be_stopped(kernel_comm, tmp_path, monkeypatch):
    # (a stand-in that never ends by itself)
    (tmp_path / "forever.py").write_text("import time\nprint('started', flush=True)\ntime.sleep(600)\n", encoding="utf-8")
    monkeypatch.setattr(editor, "RUNNABLE", ("forever",))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    number = kernel_comm.ask("run", module="forever", cwd=str(tmp_path))["id"]
    import time

    text = ""
    for _ in range(300):
        text += kernel_comm.ask("run.read", id=number)["text"]
        if "started" in text:
            break
        time.sleep(0.1)
    assert "started" in text
    kernel_comm.ask("run.stop", id=number)
    for _ in range(300):
        told = kernel_comm.ask("run.read", id=number)
        if told["done"]:
            break
        time.sleep(0.1)
    assert told["done"] and told["code"] is None


def test_what_was_made_to_turn_in_and_a_new_settings_file(kernel_comm, tmp_path):
    assert kernel_comm.ask("homework.made", folder=str(tmp_path)) == {"made": str(tmp_path / "Submission"), "when": 0, "first": ""}
    (tmp_path / "Submission").mkdir()
    for name in ("b.html", "a.ipynb"):
        (tmp_path / "Submission" / name).write_text("", encoding="utf-8")
    made = kernel_comm.ask("homework.made", folder=str(tmp_path))
    assert made["first"] == "a.ipynb" and made["when"] > 0
    # a settings file is written once, and never over one that's there
    file = tmp_path / "new" / "kilojoule.toml"
    assert kernel_comm.ask("settings.make", path=str(file)) == {"made": True}
    assert file.read_text(encoding="utf-8") == kernel_comm.ask("settings.template")["text"]
    file.write_text("# mine\n", encoding="utf-8")
    assert kernel_comm.ask("settings.make", path=str(file)) == {"made": False}
    assert file.read_text(encoding="utf-8") == "# mine\n"
    kernel_comm.receive({"content": {"data": {"id": 1, "method": "settings.make", "params": {"path": str(tmp_path / "other.toml")}}}})
    assert "is named kilojoule.toml" in kernel_comm.sent[-1]["error"]


def test_a_substances_properties_are_found_shown_looked_up_and_written(kernel_comm):
    saved = params._snapshot()
    try:
        kilojoule.setup("thermo", T="degC", quiet=True)
        found = kernel_comm.ask("properties.find", text="water")
        assert [p["name"] for p in found["properties"]] == ["water", "heavy water", "humid air"]
        assert found["properties"][0]["kind"] == "Fluids" and found["total"] > 1500
        assert {k["id"]: k["count"] for k in found["kinds"] if k["count"]} == {"fluid": 2, "humid air": 1}
        everything = kernel_comm.ask("properties.find")
        assert len(everything["properties"]) == 300 and everything["properties"][0]["kind"] == "Fluids"  # the rest by typing
        assert {p["kind"] for p in kernel_comm.ask("properties.find", kind="gas")["properties"]} == {"Ideal gases"}
        water = found["properties"][0]["id"]
        shown = kernel_comm.ask("properties.show", id=water)
        assert [m["id"] for m in shown["models"]] == ["realfluid", "idealgas"] and shown["head"].startswith("## water")
        assert shown["forms"]["realfluid"]["count"] == 2 and shown["forms"]["realfluid"]["start"] == ["temperature", "pressure"]
        assert 'kj.realfluid.Properties("water")' in shown["tail"]
        given = [{"name": "T", "value": "100", "units": "degC"}, {"name": "x", "value": "1", "units": ""}]
        state = kernel_comm.ask("properties.state", id=water, model="realfluid", given=given)
        assert {"specific_enthalpy": "2675.6 kJ/kg"}.items() <= {row["name"]: row["text"] for row in state["rows"]}.items()
        # in the notebook's own name for kiloJoule
        cells = ["import kilojoule as kilo"]
        assert kernel_comm.ask("properties.code", id=water, cells=cells)["text"] == 'water = kilo.realfluid.Properties("water")'
        code = kernel_comm.ask("properties.code", id=water, what="lookup", given=given, find="h", magic=True)
        assert code["text"].startswith("%%kilojoule\nT_1 = Quantity(100") and code["text"].endswith("h_1 = water.specific_enthalpy(temperature=T_1, quality=x_1)")
        assert code["snippet"].count("${1:1}") == 1
        # a compressible flow calculator: the same form, with its own words and values to start from
        shock = kernel_comm.ask("properties.find", text="normal shock")["properties"][0]
        assert shock["kind"] == "Compressible flow" and shock["detail"] == "kj.compressible.NormalShock"
        shown = kernel_comm.ask("properties.show", id=shock["id"])
        assert shown["labels"]["button"] == "Calculate" and shown["forms"]["normal_shock"]["values"] == {"Mach_number_ahead": "2"}
        assert "labels" not in kernel_comm.ask("properties.show", id=water)
        given = [{"name": "heat_capacity_ratio", "value": "1.4", "units": ""}, {"name": "Mach_number_ahead", "value": "2", "units": ""}]
        state = kernel_comm.ask("properties.state", id=shock["id"], given=given)
        assert {"pressure_ratio": "4.5", "Mach_number_behind": "0.57735"}.items() <= {row["name"]: row["text"] for row in state["rows"]}.items()
        code = kernel_comm.ask("properties.code", id=shock["id"], what="lookup", given=given, find="pressure_ratio", magic=True, cells=cells)
        assert code["text"] == ("%%kilojoule\ngamma = 1.4\nMa_1 = 2\nshock = kilo.compressible.NormalShock(gamma, Ma=Ma_1)\n"
                                "p_ratio = shock.p_ratio")
        kernel_comm.receive({"content": {"data": {"id": 3, "method": "properties.show", "params": {"id": "substance:none"}}}})
        assert "no properties for" in kernel_comm.sent[-1]["error"]
    finally:
        params._restore(saved)


def test_a_plot_is_found_shown_drawn_and_written(kernel_comm):
    import matplotlib

    matplotlib.use("Agg")
    saved = params._snapshot()
    try:
        kilojoule.setup("thermo", T="degC", quiet=True)
        found = kernel_comm.ask("plots.find")
        assert found["total"] == len(found["plots"]) and [p["id"] for p in found["plots"]][:2] == ["Ts", "pv"]
        assert [p["id"] for p in kernel_comm.ask("plots.find", text="psychrometric")["plots"]] == ["psychrometric", "snippet:psychrometric_chart"]
        shown = kernel_comm.ask("plots.show", id="Ts")
        assert shown["draws"] and [f["name"] for f in shown["fields"]] == ["fluid", "states"] and "Ts_diagram()" in shown["tail"]
        snippet = kernel_comm.ask("plots.show", id="snippet:line_plot")
        assert not snippet["draws"] and snippet["fields"] == [] and snippet["example"] and snippet["picture"].startswith("data:image")
        # in a kernel the notebook's states are read: one it doesn't have is named
        drawn = kernel_comm.ask("plots.draw", id="Ts", values={"states": "9"})
        assert drawn["picture"].startswith("data:image/png;base64,") and drawn["message"] == "The states table has no specific entropy and temperature for 9 yet."
        assert "no fluid named" in kernel_comm.ask("plots.draw", id="Ts", values={"fluid": "unobtainium"})["message"]
        cells = ["import kilojoule as kilo\nwater = kilo.realfluid.Properties('Water')"]
        code = kernel_comm.ask("plots.code", id="hs", values={"states": "1, 2"}, cells=cells)["cells"]
        assert [c["text"] for c in code] == ["hs = water.hs_diagram()\nfor i in [1, 2]:\n    hs.plot_state(kilo.states[i])"]
        assert kernel_comm.ask("plots.code", id="snippet:line_plot", cells=[], example=True) == kernel_comm.ask(
            "snippets.insert", id="line_plot", cells=[], example=True)
    finally:
        params._restore(saved)
