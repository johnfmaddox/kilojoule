"""Tests for kilojoule.snippets (roadmap feature 24, D167): the snippets
kiloJoule comes with run as they stand, a course's own are found, and a
file that can't be used says why"""

import ast
import re
from pathlib import Path

import pytest

import kilojoule as kj
from kilojoule import snippets
from kilojoule.snippets._syntax import escape, stops, text_of

OWN = [s for s in snippets.load(Path(snippets.__file__).parent) if not s.own]
OUTPUTS = Path(snippets.__file__).parent / "outputs"


@pytest.fixture
def course(tmp_path, monkeypatch):
    """A course folder with a `snippets` folder, and a notebook's folder in it"""
    (tmp_path / "kilojoule.toml").write_text("")
    (tmp_path / "snippets").mkdir()
    (tmp_path / "Homework").mkdir()
    monkeypatch.chdir(tmp_path / "Homework")
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "none"))
    return tmp_path / "snippets"


# ---------------------------------------------------------------- their text


@pytest.mark.parametrize("snippet, text", [
    ("${1:x} = ${2:y}$0", "x = y"),
    ("${1:x} + ${1:x} + $1 + ${1}", "x + x + x + x"),  # said once, used again
    ("$1 = ${1:x}", "x = x"),
    ("path='${1|isobaric,isentropic|}'", "path='isobaric'"),
    (r"${1|a\,b,c\|d|}", "a,b"),
    (r"t'{${1:T_out=\}}'", "t'{T_out=}'"),
    (r"'\$x\$ (${1:mm})'", "'$x$ (mm)'"),
    (r"a \\ b", "a \\ b"),
])
def test_a_snippets_text_is_what_its_stops_are_filled_in_with(snippet, text):
    assert text_of(snippet) == text


def test_escaped_text_is_itself():
    for text in ("cost = '$5'", "{a: {b}}", "a\\b", "$1 ${2:x}"):
        assert text_of(escape(text)) == text


# ---------------------------------------------------------------- kiloJoule's own


@pytest.mark.parametrize("snippet", OWN, ids=lambda s: s.id)
def test_a_snippet_is_complete(snippet):
    assert snippet.category in snippets.CATEGORIES
    assert snippet.description.endswith(".")
    assert snippet.code.endswith("$0")
    numbers = sorted(set(stops(snippet.code)) - {0})
    assert numbers == list(range(1, len(numbers) + 1))
    for code in (snippet.before, re.sub(r"\A%%kilojoule.*\n", "", snippet.text)):
        ast.parse(code)
    assert snippet.output is not None, "run tools/build_snippet_outputs.py"


def test_no_output_is_left_over():
    assert {p.stem for p in OUTPUTS.iterdir()} == {s.id for s in OWN}


@pytest.mark.parametrize("preset", sorted({s.preset for s in OWN}))
def test_every_snippet_runs(preset, tmp_path):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    header = f"import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup({preset!r}, quiet=True)"
    cells = []
    for snippet in OWN:
        if snippet.preset == preset:
            cells += [f"# {snippet.id}\n%reset -f\n{header}", *map(text_of, snippet.cells({"kj"}))]
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    nbclient.NotebookClient(notebook, timeout=180, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    # %%kilojoule shows some problems, rather than raising them
    wrong = [f"{cell.source}\n{text}" for cell in notebook.cells for o in cell.outputs
             for text in [str(o.get("data", {}).get("text/markdown", o.get("text", "")))]
             if re.search(r"Not solved|Not used by the solver|Traceback", text)]
    assert not wrong, "\n".join(wrong)


# ---------------------------------------------------------------- the cells they make


def test_the_imports_already_there_are_left_out():
    plot = snippets.get("line_plot")
    assert plot.import_lines() == ["import numpy as np", "import matplotlib.pyplot as plt"]
    assert plot.import_lines({"np", "plt"}) == []
    # numpy is only the example's
    assert plot.cells(example=False)[0].startswith("import matplotlib.pyplot as plt\n\nfig, ax")
    first, second = plot.cells({"plt"})
    assert first.startswith("import numpy as np\n\nx = ") and second == plot.code


def test_a_showcalc_cell_keeps_its_first_line():
    integrate = snippets.get("integrate")
    assert [c.split("\n")[0] for c in integrate.cells()] == ["import kilojoule as kj", "%%kilojoule"]
    assert integrate.cells({"kj"}, example=False) == [integrate.code]


def test_finding_them():
    assert kj.snippets.search("psychrometric").ids == ["psychrometric_chart"]
    assert kj.snippets.search("no such words").ids == []
    assert kj.snippets.ids()[0] == "line_plot"
    assert "| `line_plot` | Line plot |" in kj.snippets.search("plot")._repr_markdown_()
    with pytest.raises(KeyError, match="did you mean 'line_plot'"):
        kj.snippets.get("line_plt")


def test_a_snippet_shows_its_code_and_example():
    shown = kj.snippets.get("line_plot")._repr_markdown_()
    assert "ax.plot(x.to('mm').magnitude" in shown and "${" not in shown
    assert "To try it, run this first:" in shown


# ---------------------------------------------------------------- a course's own


def test_a_courses_snippets_are_found_with_kilojoules(course):
    (course / "report_plot.toml").write_text('name = "Report plot"\ncode = "kj.states ${1:x}"\n')
    (course / "report_plot.png").write_bytes(b"")
    (course / "line_plot.toml").write_text('name = "Our line plot"\ncategory = "Plots"\ncode = "plt.plot()"\n')
    found = kj.snippets.get("report_plot")
    assert found.own and found.category == "Other"
    assert found.imports == ("kilojoule",)
    assert found.output == ("image/png", course / "report_plot.png")
    assert kj.snippets.get("line_plot").name == "Our line plot"  # one with kiloJoule's name replaces it
    assert len(kj.snippets.load()) == len(OWN) + 1


@pytest.mark.parametrize("text, message", [
    ("name = ", "wrong.toml: "),
    ('name = "A"', "it needs code"),
    ('code = "x"', "it needs a name"),
    ('name = "A"\ncode = "x"\nimports = ["scipy"]', "not 'scipy'; write any other import in the code"),
    ('name = "A"\ncode = "x"\nimports = "numpy"', "imports takes a list"),
    ('name = "A"\ncode = "x"\nbody = "y"', "it has body; a snippet has"),
    ('name = "A"\ncode = "x"\ndescription = 3', "everything but imports and order is text"),
    ('name = "A"\ncode = "x"\norder = "first"', "order takes a whole number"),
])
def test_a_file_that_cannot_be_used_is_left_out_and_says_why(course, text, message):
    (course / "wrong.toml").write_text(text)
    with pytest.warns(snippets.SnippetFileWarning) as caught:
        found = kj.snippets.load()
    assert message in str(caught[0].message)
    assert found.ids == [s.id for s in OWN]
