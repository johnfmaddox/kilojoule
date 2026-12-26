"""The labels of a version's drawings (roadmap feature 22, step 5, D130)"""

import base64
import json
import re

import pytest

from kilojoule.assignments import find_problem
from kilojoule.problems import _figures, _vary
from kilojoule.problems._figures import _fill_label, convert_svg, fill_svg, find_inkscape
from kilojoule.problems._vary import Value, make_version, read_record, version_state

needs_inkscape = pytest.mark.skipif(find_inkscape() is None, reason="needs Inkscape")


def num(text):
    return Value(float(text), text)


A = {"D": num("25"), "T_inf": num("-10"), "m": num("0.35"), "u_m": num("0.5"), "phi": num("0.70"),
     "fluid": Value("Air", "Air", "air")}
B = {"D": num("30"), "T_inf": num("5"), "m": num("0.4"), "u_m": num("0.75"), "phi": num("0.55"),
     "fluid": Value("Nitrogen", "Nitrogen", "nitrogen")}


def mpl_svg(*labels, size=(4, 3), backing=()):
    """A matplotlib drawing with `labels`: (x, y, text, gid, rotation)"""
    import matplotlib
    from matplotlib.figure import Figure

    from kilojoule import fonts

    with matplotlib.rc_context({"font.family": fonts.register(), "mathtext.fontset": "cm", "svg.fonttype": "path"}):
        figure = Figure(figsize=size)
        for n, (x, y, text, *more) in enumerate(labels):
            gid, rotation = (list(more) + [None, 0])[:2]
            figure.text(x, y, text, gid=gid, rotation=rotation or 0, ha="center", color="#5f5f5f", fontsize=8.5,
                        bbox=dict(fc="white", ec="none") if n in backing else None)
        import io

        out = io.StringIO()
        figure.savefig(out, format="svg")
    return out.getvalue()


def comments(svg):
    return re.findall(r"<!-- (.*?) -->", svg)


# ------------------------------------------------------------- labels


@pytest.mark.parametrize("label, new", [
    (r"$D$ = 25$\,$mm", r"$D$ = 30$\,$mm"),
    (r"$T_\infty$ = −10$\,$°C", r"$T_\infty$ = 5$\,$°C"),
    (r"$T_{\infty}$ = $-10$ °C", r"$T_{\infty}$ = $5$ °C"),
    (r"$u_\mathrm{m}$ = 0.5$\,$m/s", r"$u_\mathrm{m}$ = 0.75$\,$m/s"),
    (r"pipe, $D$ = 25.0 mm, $m$ = 0.350 kg", r"pipe, $D$ = 30 mm, $m$ = 0.4 kg"),
    (r"$D = 25$ mm", r"$D = 30$ mm"),
    (r"$\phi$ = 70%", r"$\phi$ = 55%"),
])
def test_a_label_naming_the_given_is_filled(label, new):
    found = _fill_label(label, [], A, B)
    assert found.text == new and not found.left and not found.warnings


def test_other_labels_are_filled_when_marked():
    assert _fill_label("25 mm pipe", [], A, B).text is None
    assert [n for n, _ in _fill_label("25 mm pipe", [], A, B).left] == ["D"]
    assert _fill_label("25 mm pipe", ["D"], A, B).text == "30 mm pipe"
    assert _fill_label("0.35 kg of Air", ["m", "fluid"], A, B).text == "0.4 kg of nitrogen"
    # another symbol's 25, a subscript, a longer number and an exponent aren't D's
    assert _fill_label("$D_{25}$ = 125 mm", [], A, B).left == []
    assert _fill_label("$L_D$ = 25 mm", [], A, B).text is None


def test_labels_that_dont_fit_are_reported():
    found = _fill_label("$D$ = 2.5 cm", [], A, B)
    assert found.text is None and "shows 2.5 for D, not version A's 25" in found.warnings[0]
    assert "doesn't show version A's 25" in _fill_label("wide pipe", ["D"], A, B).warnings[0]
    twice = _fill_label("25 mm by 25 mm", ["D"], A, B)
    assert twice.text is None and "more than once" in twice.warnings[0]


# ---------------------------------------------------------------- SVG


def test_a_matplotlib_drawings_labels_are_drawn_again():
    svg = mpl_svg((0.5, 0.8, r"$D$ = 25$\,$mm"), (0.5, 0.5, "0.35 kg", "given-m-2"), (0.2, 0.5, r"$m$ = 0.35 kg", None, 90),
                  (0.5, 0.2, "wall & floor"), backing=[1])
    filled = fill_svg(svg, A, B)
    assert comments(filled.text) == [r"$D$ = 30$\,$mm", "0.4 kg", r"$m$ = 0.4 kg", "wall &amp; floor"]
    assert filled.filled == ["D", "m"] and not filled.left and not filled.warnings
    # every glyph used is defined once, and the last label (as it was) still has its own
    used, defined = set(re.findall(r'xlink:href="#([^"]+)"', filled.text)), re.findall(r'\bid="([^"]+)"', filled.text)
    assert used <= set(defined) and len(defined) == len(set(defined))
    assert filled.text.count('style="fill: #5f5f5f"') == 4 and "rotate(-90)" in filled.text
    import xml.etree.ElementTree as ET

    ET.fromstring(filled.text)


def test_a_label_is_drawn_as_matplotlib_draws_it():
    """The new label is what the drawing itself would have with the version's value"""
    same = {**A, "D": num("30")}
    filled = fill_svg(mpl_svg((0.5, 0.8, r"$D$ = 25$\,$mm")), {"D": A["D"]}, same).text
    wanted = mpl_svg((0.5, 0.8, r"$D$ = 30$\,$mm"))

    def glyphs(svg):
        return re.findall(r'<use xlink:href="#(?:kj\d+-)?([^"]+)"( transform="[^"]*")?', svg)

    def place(svg):
        return [float(v) for v in re.search(r"translate\(([\d.]+) ([\d.]+)\) scale", svg).groups()]

    assert glyphs(filled) == glyphs(wanted)
    assert place(filled) == pytest.approx(place(wanted), abs=0.3)


def test_a_longer_label_widens_its_white_backing_and_a_column_keeps_its_edge():
    svg = mpl_svg((0.5, 0.8, "Air", "given-fluid"), backing=[0])
    filled = fill_svg(svg, A, B).text
    assert comments(filled) == ["nitrogen"] and re.search(r'<g transform="translate\([-\d.]+ 0\) scale\([1-9]', filled)
    left = re.search(r'translate\((\S+) ', svg).group(1)
    column = svg.replace("</svg>", f'<!-- x --><g style="" transform="translate({left} 9) scale(0.1 -0.1)"></g></svg>')
    moved = re.search(r'translate\((\S+) \S+\) scale\(0.085', fill_svg(column, A, B).text).group(1)
    assert float(moved) == pytest.approx(float(left), abs=1e-3)


def test_svg_text_elements():
    svg = ('<svg><text x="1">T<tspan dy="2">∞</tspan> = -10 °C</text><g id="given-D">\n<text>25 mm</text></g>'
           '<text id="given-fluid">hot <tspan>air</tspan> &amp; steam</text><text>0.5 mm</text>'
           '<text>u<tspan>m</tspan> = 0.5 m/s</text><text id="given-x">x</text></svg>')
    filled = fill_svg(svg, A, B)
    assert filled.text == (
        '<svg><text x="1">T<tspan dy="2">∞</tspan> = 5 °C</text><g id="given-D">\n<text>30 mm</text></g>'
        '<text id="given-fluid">hot <tspan>nitrogen</tspan> &amp; steam</text><text>0.5 mm</text>'
        '<text>u<tspan>m</tspan> = 0.75 m/s</text><text id="given-x">x</text></svg>')
    # 0.5 mm isn't u_m, whose own label says m/s
    assert filled.left == [] and filled.warnings == ["a label is marked given-x, but x isn't a varied given"]


# ----------------------------------------------------------- versions


PNG = b"\x89PNG\r\n\x1a\n" + b"\0\0\0\rIHDR" + (800).to_bytes(4, "big") + (600).to_bytes(4, "big")


@pytest.fixture
def problem(tmp_path, monkeypatch):
    """A problem whose statement embeds a drawing and includes its PDF"""
    folder = tmp_path / "Pipe"
    (folder / "attachments").mkdir(parents=True)
    picture = {"pipe.png": {"image/png": base64.b64encode(PNG).decode()}}
    cells = [{"cell_type": "markdown", "metadata": {}, "attachments": picture,
              "source": "# Pipe\n$25$<!--[given D]--> mm\n\n![pipe.png](attachment:pipe.png)"},
             {"cell_type": "raw", "metadata": {}, "source": "\\includegraphics[width=2in]{attachments/My Pipe} % {no}"},
             {"cell_type": "code", "metadata": {}, "execution_count": 1, "outputs": [],
              "source": "D = Quantity(25, 'mm')  #[vary=30,35]"}]
    (folder / "Pipe.ipynb").write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4,
                                                   "nbformat_minor": 5}, indent=1), encoding="utf-8")
    (folder / "problem.toml").write_text('schema = 1\nid = "HT-0001"\ntitle = "Pipe"\n', encoding="utf-8")
    for name in ("pipe", "My Pipe"):
        (folder / "attachments" / f"{name}.svg").write_text(mpl_svg((0.5, 0.5, r"$D$ = 25$\,$mm")), encoding="utf-8")
    (folder / "attachments" / "pipe.png").write_bytes(PNG)
    (folder / "attachments" / "My Pipe.pdf").write_bytes(b"old")
    (tmp_path / _vary.SALT_FILE).write_text("salt\n", encoding="utf-8")
    monkeypatch.setattr(_vary, "run_version", lambda path, plan, **kw: _vary.RunResult())
    return folder


def test_a_versions_drawings_and_embedded_pictures_are_its_own(problem, monkeypatch):
    asked = []

    def convert(svg, kinds, width=None):
        asked.append((svg.name, kinds, width))
        return {k: b"new " + k.encode() for k in kinds}

    monkeypatch.setattr(_figures, "convert_svg", convert)
    before = {p.name: p.read_bytes() for p in problem.rglob("*") if p.is_file()}
    made = make_version(problem, "B")
    value = made.values["D"].text
    assert made.warnings == [] and made.unfinished == []
    assert asked == [("pipe.svg", ["png"], 800), ("My Pipe.svg", ["pdf"], None)]
    files = made.folder / "attachments"
    assert comments((files / "pipe.svg").read_text(encoding="utf-8")) == [rf"$D$ = {value}$\,$mm"]
    assert (files / "pipe.png").read_bytes() == b"new png" and (files / "My Pipe.pdf").read_bytes() == b"new pdf"
    nb = json.loads(made.notebook.read_text(encoding="utf-8"))
    assert base64.b64decode(nb["cells"][0]["attachments"]["pipe.png"]["image/png"]) == b"new png"
    # the problem's own files are as they were
    assert all((next(p for p in problem.rglob(n) if "Versions" not in p.parts)).read_bytes() == data
               for n, data in before.items())
    # a drawing that changes makes the version out of date
    folder = find_problem(problem)
    assert set(read_record(made.folder)["figures"]) == {"attachments/pipe.svg", "attachments/My Pipe.svg"}
    assert version_state(folder, "B") == "built"
    (problem / "attachments" / "pipe.svg").write_text("<svg/>", encoding="utf-8")
    assert version_state(folder, "B") == "stale"


def test_without_inkscape_the_pictures_are_reported_and_made_later(problem, monkeypatch):
    monkeypatch.setattr(_figures, "find_inkscape", lambda: None)
    made = make_version(problem, "B")
    assert made.unfinished == ["pipe", "My Pipe"]
    assert any(w.startswith("the figure pipe: its PNG still shows version A's values: install Inkscape")
               for w in made.warnings)
    assert (made.folder / "attachments" / "pipe.png").read_bytes() == PNG
    folder = find_problem(problem)
    assert version_state(folder, "B") == "built"
    monkeypatch.setattr(_figures, "find_inkscape", lambda: "inkscape")
    assert version_state(folder, "B") == "stale"


def test_an_unmarked_label_is_reported(problem, monkeypatch):
    svg = mpl_svg((0.5, 0.5, "25 mm pipe"))
    for name in ("pipe", "My Pipe"):
        (problem / "attachments" / f"{name}.svg").write_text(svg, encoding="utf-8")
    monkeypatch.setattr(_figures, "convert_svg", lambda *a: pytest.fail("nothing to convert"))
    made = make_version(problem, "B")
    assert made.warnings[0].startswith("the figure pipe still shows version A's value of D: in the drawing, write its "
                                       "symbol (D = ...) or give the label the ID given-D")


@needs_inkscape
def test_inkscape_makes_the_picture_at_the_size_asked(tmp_path):
    svg = tmp_path / "a drawing.svg"
    svg.write_text(mpl_svg((0.5, 0.5, "$D$ = 25 mm")), encoding="utf-8")
    made = convert_svg(svg, ["png", "pdf"], width=640)
    assert _figures._png_width(made["png"]) == 640 and made["pdf"].startswith(b"%PDF")
    assert [p.name for p in tmp_path.iterdir()] == ["a drawing.svg"]
