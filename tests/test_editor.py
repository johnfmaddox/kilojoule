# -*- coding: utf-8 -*-
"""Tests for kilojoule.editor, what the VS Code extension asks: reading a
notebook's setup, finding formulas, the snippets it inserts, and the
line-by-line server"""

import ast
import json
import os
import subprocess
import sys

import pytest

import kilojoule
from kilojoule import editor, formulas, params
from kilojoule.formulas._sets import library


@pytest.fixture
def session(monkeypatch, tmp_path):
    """A session whose changes of folder and settings are undone"""
    folder = os.getcwd()
    saved = params._snapshot()
    yield editor.Session()
    os.chdir(folder)
    params._restore(saved)
    library.reload()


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
    reply = ask(session, "formulas.call", id="heat_transfer.dittus_boelter", comments=False, showcalc=True)
    name = formulas.dittus_boelter.output
    assert reply["snippet"].startswith("%%showcalc\n${1:" + name + "} = kj.formulas.dittus_boelter(")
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
    assert solved["code"].startswith("```python\n%%showcalc\nt = kj.Variable('min')")


def test_a_snippet_is_inserted_as_the_notebook_needs_it(session):
    alone, = ask(session, "snippets.insert", id="line_plot", cells=[SETUP_CELL])["cells"]
    assert alone["text"].startswith("import matplotlib.pyplot as plt\n\nfig, ax")
    assert "ax.plot(${1:x}.to(" in alone["snippet"]
    data, plot = ask(session, "snippets.insert", id="line_plot", cells=[SETUP_CELL], example=True)["cells"]
    assert "np.linspace" in data["text"] and plot["text"].startswith("fig, ax")
    renamed, = ask(session, "snippets.insert", id="integrate", cells=["import kilojoule as kilo"])["cells"]
    assert "t = kilo.Variable('min')" in renamed["text"] and "kj." not in renamed["snippet"]
    inside, = ask(session, "snippets.insert", id="integrate", cells=[SETUP_CELL], example=True, cursor=True)["cells"]
    assert inside["text"].startswith("Qdot_0 = ") and "%%showcalc" not in inside["text"]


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
def kernel_comm(monkeypatch):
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
