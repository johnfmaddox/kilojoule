"""Tests for kilojoule.gallery: each part draws
its picture, and its code fits the notebook it goes in"""

import ast
import re
import warnings

import pytest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import kilojoule as kj
from kilojoule import figures, gallery
from kilojoule.gallery import Drawn
from kilojoule.schemdraw import thermo
from kilojoule.snippets._syntax import stops, text_of

PARTS = gallery.load()
#: a notebook that has started a figure
STARTED = "import kilojoule as kj\nfrom kilojoule.schemdraw import thermo\nfs = kj.figures\nfs.use_style()"


@pytest.fixture(autouse=True)
def style():
    with plt.rc_context():
        yield
    plt.close("all")


def run(code):
    space = {}
    exec("from kilojoule.symbols import *", space)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
        exec(code, space)
    return space


def have(*cells):
    return gallery.read([ast.parse(cell) for cell in cells])


@pytest.mark.parametrize("part", PARTS, ids=lambda p: p.id)
def test_a_part_is_complete_and_draws(part):
    assert part.category in gallery.CATEGORIES and part.frame in gallery.FRAMES
    assert part.description.endswith(".") and part.code.endswith("$0")
    numbers = sorted(set(stops(part.code)) - {0})
    assert numbers == list(range(1, len(numbers) + 1))
    assert part.picture.is_file(), "run tools/build_gallery.py"
    space = run(text_of(part.whole()))
    fig = space["fig"] if "fig" in space else figures._drawing_figure(space["d"])
    fig.canvas.draw()


@pytest.mark.parametrize("part", [p for p in PARTS if p.frame != "none" and not p.around], ids=lambda p: p.id)
def test_a_part_goes_in_a_figure_that_is_started(part):
    frame = "fig, ax = fs.canvas(6, 4)" if part.frame == "canvas" else "d = fs.drawing(show=False)"
    run(f"{STARTED}\n{frame}\n{text_of(part.alone(have(STARTED)))}")


@pytest.mark.parametrize("part", PARTS, ids=lambda p: p.id)
def test_a_part_keeps_the_names_of_the_symbols(part):
    """A part's cell goes in a notebook whose first lines are ``from
    kilojoule.symbols import *``, where ``x``, ``y``, ``T`` and the rest
    are the tables' columns: assigning one would break the cells after it.
    ``d`` may be assigned: alone it's a notebook's own name, and ``d(...)``
    is the derivative in a ``%%kilojoule`` cell all the same"""
    from kilojoule import symbols

    assigned = set()
    for node in ast.walk(ast.parse(text_of(part.whole()))):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):  # assignments, loop and with targets
            assigned.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assigned.add(node.name)
        elif isinstance(node, ast.alias):
            assigned.add((node.asname or node.name).split(".")[0])
    assert sorted(assigned & set(symbols.__all__) - {"d"}) == []


def test_no_picture_is_left_over():
    assert {p.name for p in gallery._PICTURES.iterdir()} == {p.picture.name for p in PARTS}


def test_the_parts_cover_what_there_is_to_draw():
    code = "\n".join(p.around + p.code for p in PARTS)
    drawn = [n for n in figures.__all__ if callable(getattr(figures, n))]
    # what the others are made of, and what a figure is finished with
    helpers = {"use_style", "canvas", "trim", "save", "unit_text", "qty", "stipple", "batt", "schemdraw_style", "drawing", "Stealth", "Heads"}
    assert [n for n in drawn if n not in helpers and f"fs.{n}(" not in code] == []
    assert [m for m in figures.MATERIALS if f'"{m}"' not in code] == []
    parts = {n for n in dir(thermo) if isinstance(getattr(thermo, n), type)} - {"Crossover", "StateLabelInline"}  # a pipe's own
    assert [n for n in parts if f"thermo.{n}(" not in code] == []


def test_what_a_notebook_has():
    assert have("import kilojoule as kj", "fs = kj.figures\nfs.use_style()") == Drawn(frozenset(), "kj", "fs", True)
    assert have("import kilojoule\nfigs = kilojoule.figures") == Drawn(frozenset(), "kilojoule", "figs")
    assert have("from kilojoule import figures as f") == Drawn(frozenset(), None, "f")
    assert have("import kilojoule.figures as f") == Drawn(frozenset(), None, "f")
    assert have("from kilojoule.schemdraw import thermo, common\nfrom matplotlib import pyplot as plt\nimport numpy as np").names \
        == {"thermo", "plt", "np"}
    assert have("other.figures\nx = other.figures") == Drawn()


def test_a_cell_has_what_the_notebook_does_not():
    water = gallery.get("water")
    assert text_of(water.whole()).split("\n")[:5] == [
        "import kilojoule as kj", "", "fs = kj.figures", "fs.use_style()", ""]
    assert text_of(water.whole(have(STARTED))).startswith("fig, ax = fs.canvas(4, 2.4)\nfs.fluid(")
    pump = gallery.get("pump")
    assert text_of(pump.whole(have("import kilojoule as kilo"))).startswith(
        "from kilojoule.schemdraw import thermo\n\nfs = kilo.figures\nfs.use_style()\n\nwith fs.drawing() as d:\n    pump = d.add(")


def test_a_part_alone_is_in_the_notebooks_names():
    water, pump = gallery.get("water"), gallery.get("pump")
    assert water.alone(have("import kilojoule as kilo")).startswith("kilo.figures.fluid(ax, ${1:0.5}")
    assert water.alone(have("from kilojoule import figures as f")).startswith("f.fluid(ax")
    assert water.alone().startswith("import kilojoule as kj\nkj.figures.fluid(ax")
    assert pump.alone(have(STARTED)) == pump.code
    assert pump.alone(have("import kilojoule as kj")) == f"from kilojoule.schemdraw import thermo\n{pump.code}"
    cycle = gallery.get("cycle")
    assert cycle.alone(have(STARTED)) == cycle.whole(have(STARTED))


def test_finding_them():
    assert kj.gallery.search("two streams").ids == ["two_streams"]
    assert kj.gallery.search("no such words").ids == []
    assert kj.gallery.ids()[0] == "schematic"
    assert "| `tube` | Tube |" in kj.gallery.search("tube")._repr_markdown_()
    with pytest.raises(KeyError, match="did you mean 'turbine'"):
        kj.gallery.get("turbin")
    shown = kj.gallery.get("tube")._repr_mimebundle_()["text/markdown"]
    assert "fs.tube(ax, (1.5, 1.5)" in shown and "data:image/png;base64," in shown and not re.search(r"\$\{", shown)
