# -*- coding: utf-8 -*-
"""Tests for tools/build_formula_figures.py, which draws the formula
library's figures made with kilojoule.figures: each one it draws is a file
in its set, shown by a formula there with the drawing's caption, a file
that a notebook page can hold beside the others, and one with a small copy
that a table of search results shows in its place."""

import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from kilojoule import formulas
from kilojoule.formulas import Formula
from kilojoule.formulas._figures import THUMBNAIL_HEIGHT

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_formula_figures",
                                               ROOT / "tools" / "build_formula_figures.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

#: "set/name" of each figure in each set it's drawn for
NAMES = sorted(f"{where}/{name}" for name, (sets, *_) in tool.FIGURES.items() for where in sets)


def file_of(name):
    where, name = name.split("/")
    return tool.FORMULAS / where / "figures" / f"{name}.svg"


def shown_by():
    """figure file -> [(formula ID, the figure entry)]"""
    shown = {}
    for formula_id in formulas.ids():
        for figure in formulas.get(formula_id).figures:
            shown.setdefault(figure.path.resolve(), []).append((formula_id, figure))
    return shown


@pytest.fixture(scope="module")
def uses():
    return shown_by()


def test_there_are_figures():
    assert len(NAMES) >= 140
    assert {name.split("/")[0] for name in NAMES} >= {"fluids", "heat_transfer", "solids", "thermo"}


@pytest.mark.parametrize("name", NAMES)
def test_each_figure_is_a_file_a_formula_shows(name, uses):
    where, function = name.split("/")[0], tool.FIGURES[name.split("/")[1]][3]
    assert file_of(name).is_file()
    users = uses.get(file_of(name).resolve(), [])
    assert users, f"no formula shows {name}"
    caption = " ".join(function.__doc__.split())
    for formula_id, figure in users:
        assert formula_id.startswith(where + "."), "a figure is shown by its own set's formulas"
        assert figure.caption == caption, f"{formula_id}: the caption is the drawing's docstring"


@pytest.mark.parametrize("name", NAMES)
def test_each_file_can_share_a_page(name):
    text = file_of(name).read_text(encoding="utf-8")
    ET.fromstring(text)                                   # well-formed
    assert "<text" not in text, "lettering is drawn as paths, so no font is needed"
    assert "<dc:date>" not in text, "no date, so a rebuild changes nothing"
    ids = re.findall(r' id="([^"]+)"', text)
    assert len(ids) == len(set(ids))
    assert all(i.startswith(f"kj-{file_of(name).stem}-") for i in ids), "ids that no other figure has"
    referred = set(re.findall(r'(?:href="#|url\(#)([^")]+)', text))
    assert referred == set(ids)
    assert len(text.encode("utf-8")) < 120_000


@pytest.mark.parametrize("name", NAMES)
def test_each_figure_has_a_small_copy_for_search_tables(name, uses):
    small = file_of(name).parent / "thumbnails" / f"{file_of(name).stem}.png"
    assert small.is_file()
    with Image.open(small) as image:
        assert abs(image.height - 2 * THUMBNAIL_HEIGHT) <= 2, "twice the height it's shown at"
    assert small.stat().st_size < 8_000 < file_of(name).stat().st_size
    figure = uses[file_of(name).resolve()][0][1]
    assert figure.thumbnail_path == small
    shown = figure.thumbnail()
    assert shown.startswith('<img src="data:image/png;base64,') and f'height="{THUMBNAIL_HEIGHT}"' in shown
    assert len(shown) < 12_000
    assert figure._repr_mimebundle_()["image/svg+xml"].startswith("<?xml"), "shown full size, it's the drawing"


def test_every_figure_of_the_library_is_drawn_by_the_tool(uses):
    drawn = {file_of(name).resolve() for name in NAMES}
    assert set(uses) == drawn
    # the theory pages' own figures are drawn by tools/build_theory_figures.py (tests/test_theory_figures.py)
    on_disk = {f.resolve() for f in tool.FORMULAS.rglob("figures/*.svg") if f.parents[1].name not in ("concepts", "theory")}
    assert on_disk == drawn, "a figure file that no drawing makes, or the other way around"


def test_a_figure_of_ones_own_is_its_own_thumbnail_unless_it_has_a_small_copy(tmp_path):
    folder = tmp_path / "set"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "sketch.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"/>', encoding="utf-8")
    f = Formula("doubling", name="Doubling", kind="definition", equation="y = 2*x", symbols={"y": {}, "x": {}},
                figures=[{"file": "figures/sketch.svg", "caption": "What x and y measure"}], source=folder / "doubling.toml")
    [figure] = f.figures
    assert figure.thumbnail_path == figure.path
    assert figure.thumbnail().startswith('<img src="data:image/svg+xml;base64,')
    (folder / "figures" / "thumbnails").mkdir()
    tool.build(["nozzle"], folder=tmp_path / "drawn")
    small = (tmp_path / "drawn" / "thumbnails" / "nozzle.png").read_bytes()
    (folder / "figures" / "thumbnails" / "sketch.png").write_bytes(small)
    assert figure.thumbnail_path == folder / "figures" / "thumbnails" / "sketch.png"
    assert figure.thumbnail().startswith('<img src="data:image/png;base64,')
    assert figure._repr_mimebundle_()["image/svg+xml"].startswith("<svg")


def test_a_search_table_with_the_small_copies_stays_light():
    found = formulas.search("drag")
    assert len(found) >= 10 and len(found.figures) >= 5
    table = found._repr_markdown_()
    assert "data:image/png;base64," in table
    assert len(table) < 100_000


@pytest.mark.parametrize("name", ["build_formula_figures.py", "build_theory_figures.py"])
def test_no_function_of_the_tool_replaces_another(name):
    written = re.findall(r"^def (\w+)", (Path(tool.__file__).parent / name).read_text(encoding="utf-8"), re.M)
    assert sorted(written) == sorted(set(written))


def test_own_ids_renames_what_is_referred_to_and_drops_the_rest():
    svg = ('<svg><defs><path id="a" d="M0 0"/><clipPath id="p1"><rect/></clipPath></defs>'
           '<g id="axes_1"><use xlink:href="#a"/><g clip-path="url(#p1)"><use xlink:href="#a"/></g></g></svg>')
    assert tool.own_ids(svg, "nozzle") == (
        '<svg><defs><path id="kj-nozzle-1" d="M0 0"/><clipPath id="kj-nozzle-2"><rect/></clipPath></defs>'
        '<g><use xlink:href="#kj-nozzle-1"/><g clip-path="url(#kj-nozzle-2)"><use xlink:href="#kj-nozzle-1"/></g></g></svg>')


@pytest.mark.parametrize("name", ["nozzle", "drag_curves"])
def test_building_twice_gives_the_same_files(name, tmp_path):
    tool.build([name], folder=tmp_path / "a")
    tool.build([name], folder=tmp_path / "b")
    first = (tmp_path / "a" / f"{name}.svg").read_bytes()
    assert first == (tmp_path / "b" / f"{name}.svg").read_bytes()
    assert first.startswith(b"<?xml")
    small = (tmp_path / "a" / "thumbnails" / f"{name}.png").read_bytes()
    assert small == (tmp_path / "b" / "thumbnails" / f"{name}.png").read_bytes()
    assert small.startswith(b"\x89PNG")


def test_the_command_lists_and_rejects(capsys):
    assert tool.main(["thermo", "--list"]) == 0
    listed = capsys.readouterr().out.split()
    assert listed and all(line.startswith("thermo/") for line in listed)
    with pytest.raises(SystemExit):
        tool.main(["no_such_figure"])
