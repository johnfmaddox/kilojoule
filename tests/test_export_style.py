"""Tests for the look of an export (``style=`` of ``export_html()`` and
``export_pdf()``, and the ``display.export_style`` setting): the text of a
notebook's saved outputs with its colors, small ± and boxes taken out."""

import json
import re

import nbformat
import pytest

import kilojoule as kj
from kilojoule import Quantity, params
from kilojoule import export as export_mod
from kilojoule._params import ParameterError
from kilojoule.display import Calculations
from kilojoule.export import _style

BLACK, FULL, UNBOXED = (frozenset({change}) for change in ("black", "full-size", "unboxed"))
REPORT, PUBLICATION = _style.changes("report"), _style.changes("publication")


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(tmp_path / "config"))
    params.reset()
    yield
    params.reset(user_file=False)


def _run(source, **kwargs):
    namespace = {"Quantity": Quantity, "kj": kj, "params": params}
    return Calculations(namespace=namespace, input_string=source, **kwargs).cell_output


def _balanced(text):
    return text.count("{") == text.count("}")


def _notebook(*texts, markdown="", metadata=None, kind="text/markdown"):
    cells = [nbformat.v4.new_markdown_cell(markdown)] if markdown else []
    outputs = [nbformat.v4.new_output("display_data", data={kind: text}, metadata=metadata or {}) for text in texts]
    return nbformat.v4.new_notebook(cells=[*cells, nbformat.v4.new_code_cell("pass", outputs=outputs)])


# ------------------------------------------------------- what each takes out


def test_a_report_is_black_with_each_uncertainty_at_its_values_size():
    shown = _run("h = Quantity('25.0 ± 1.2 W/m^2/K') #[uncertainty=result]")
    assert r"\color" in shown and r"\scriptstyle" in shown
    made = _style.restyled(shown, REPORT)
    assert r"\left(25.0 \pm 1.2\right)\ \frac{\mathrm{W}}" in made
    assert "color" not in made and "scriptstyle" not in made and _balanced(made)


def test_a_percentage_keeps_the_space_after_the_units():
    shown = _run("L = Quantity('2.50 ± 0.05 m') #[uncertainty=result,relative]")
    made = _style.restyled(shown, REPORT)
    assert re.search(r"2\.50\\ \\mathrm\{m\}\\ \\pm 2\\?\S*%", made), made
    assert _balanced(made)


def test_a_correlations_uncertainty_is_still_told_apart():
    shown = _run('Re = Quantity(5.0e4, "")\nPr = Quantity(0.705, "")\n'
                 'Nu = kj.formulas.dittus_boelter(Re_D=Re, Pr=Pr, process="heating") #[uncertainty=result]')
    made = _style.restyled(shown, REPORT)
    assert "CC5F14" in shown and r"\color" not in made
    assert re.search(r"\\pm \d+_\{\\mathrm\{corr\}\}", made), made
    assert _balanced(made)


@pytest.mark.parametrize("digits", ["matched", "correlation", "plus-minus", "fade", "underline", "plain", "plain,blue"])
def test_every_digit_style_comes_out_as_plain_digits(digits):
    source = "V = Quantity('3.14 ± 0.22 m/s') #[uncertainty=result]"
    params["display.digit_style"] = digits
    styled = _style.restyled(_run(source), REPORT)
    assert r"\left(3.14 \pm 0.22\right)" in styled


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_boxes_and_double_underlines_stay_in_a_report_and_go_from_a_publication():
    shown = _run("a = Quantity('2.0 m')\nb = 3*a #[box]\nc = 2*b #[emph]")
    report, publication = _style.restyled(shown, REPORT), _style.restyled(shown, PUBLICATION)
    assert r"\boxed{" in report and r"\underline{\underline{" in report
    assert r"\boxed" not in publication and r"\underline" not in publication
    assert _balanced(report) and _balanced(publication)
    assert r"12.0\ \mathrm{m}" in publication


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_a_shade_is_gray_in_a_report_and_gone_from_a_publication():
    params["styles.emphasis"] = kj.Style("yellow", "shaded")
    shown = _run("a = Quantity('2.0 m')\nb = 3*a #[emph]")
    assert r"\colorbox{yellow}" in shown
    report, publication = _style.restyled(shown, REPORT), _style.restyled(shown, PUBLICATION)
    assert "yellow" not in report and report.count(r"\colorbox{lightgray}") == 4
    assert r"\colorbox" not in publication and r"\mathchoice" not in publication
    assert r"6.0\ \mathrm{m}" in publication and _balanced(publication)


def test_an_unknown_keeps_its_mark_in_black():
    made = _style.restyled(_run("x = kj.Unknown('m')"), REPORT)
    assert r"\bullet" in made and r"\color" not in made and _balanced(made)


@pytest.mark.parametrize("text, made, says", [
    (r"\color{red}{x} + \textcolor{blue}{y}", BLACK, "{x} + {y}"),
    (r"\color[HTML]{CC5F14} x", BLACK, "x"),
    (r"a \cdot\color{red}b \cdot\color{red}{c}", BLACK, r"a \cdot b \cdot{c}"),
    ('<td style="color: red; text-align: right">3</td>', BLACK, '<td style="text-align: right">3</td>'),
    ('<span style="color:red">3</span>', BLACK, "3"),
    ('<td style="background-color: red">3</td>', BLACK, '<td style="background-color: red">3</td>'),
    ("the color: red", BLACK, "the color: red"),
    (r"\boxed{ \frac{a}{b} } + c", UNBOXED, r" \frac{a}{b}  + c"),
    (r"\boxed{ a", UNBOXED, r"\boxed{ a"),
    (r"\underline{\underline{a}b}", UNBOXED, r"\underline{\underline{a}b}"),
    (r"x \pm 3", FULL, r"x \pm 3"),
    (r"{\color{red}{{\scriptstyle \pm\,3}}}", FULL, r"{\color{red}{{\pm\,3}}}"),
    (r"\color{red}{x}", FULL, r"\color{red}{x}"),
])
def test_each_change_does_only_its_own(text, made, says):
    assert _style.restyled(text, made) == says


# ------------------------------------------------------------ a notebook


def test_the_current_style_changes_nothing():
    nb = _notebook(r"$\color{red}{x}$", markdown=r"$\color{red}x$")
    before = json.dumps(nb)
    assert _style.restyle_notebook(nb, "current") == 0 and json.dumps(nb) == before


def test_text_you_wrote_loses_only_its_colors():
    nb = _notebook(markdown='A <span style="color:red">red</span> word, `\\color{red}` and '
                            r"$\color{blue}\boxed{x \pm 3}$")
    assert _style.restyle_notebook(nb, "publication") == 1
    assert nb.cells[0].source == r"A red word, `\color{red}` and $\boxed{x \pm 3}$"


def test_outputs_kept_as_lines_and_pictures():
    nb = _notebook("x")
    nb.cells[0].outputs[0]["data"] = {"text/latex": ["$\\color{red}\n", "{x}$"], "image/svg+xml": '<g style="color:red"/>'}
    assert _style.restyle_notebook(nb, "report") == 1
    data = nb.cells[0].outputs[0]["data"]
    assert isinstance(data["text/latex"], list) and "".join(data["text/latex"]) == "$\n{x}$"
    assert data["image/svg+xml"] == '<g style="color:red"/>'


# ------------------------------------------------------ which one is used


def test_an_exports_own_style_goes_first_then_the_notebooks_then_the_setting():
    kept = _notebook("x", metadata={"kilojoule": {"export_style": "publication"}})
    params["display.export_style"] = "report"
    assert _style.chosen(kept, "black", here=False) == "black"
    assert _style.chosen(kept, "current", here=False) == "current"
    assert _style.chosen(kept, None, here=False) == "publication"
    assert _style.chosen(kept, None, here=True) == "report"
    assert _style.chosen(_notebook("x"), None, here=False) == "report"


def test_a_notebooks_outputs_keep_the_style_it_sets():
    def saved():
        calc = Calculations(namespace={"Quantity": Quantity}, input_string="a = Quantity('2.0 m')")
        return (calc._display_metadata().get("metadata") or {}).get("kilojoule") or {}

    assert "export_style" not in saved()
    params["display.export_style"] = "report"
    assert saved()["export_style"] == "report"


@pytest.mark.parametrize("given, kept", [("Report", "report"), ("black, unboxed", "black,unboxed"),
                                         ("report,report", "report")])
def test_a_style_is_a_name_or_words(given, kept):
    params["display.export_style"] = given
    assert params["display.export_style"] == kept


@pytest.mark.parametrize("wrong", ["publicaton", "", "black,", None, 3])
def test_a_style_that_isnt_one_is_an_error(wrong):
    with pytest.raises(ParameterError):
        params["display.export_style"] = wrong


def test_a_misspelled_style_is_said_before_anything_is_exported(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")  # no LaTeX: the style's name is still what is said first
    path = tmp_path / "a.ipynb"
    nbformat.write(_notebook("x"), path)
    for export in (export_mod.export_html, export_mod.export_pdf):
        with pytest.raises(ValueError, match="Did you mean 'publication'"):
            export(filename=str(path), style="publicaton")
    assert [f.name for f in tmp_path.iterdir()] == ["a.ipynb"]


# ---------------------------------------------------------- the document


def test_the_pages_links_and_latex_colors(tmp_path):
    page, tex = tmp_path / "a.html", tmp_path / "a.tex"
    for style, changed in (("current", False), ("unboxed", False), ("report", True)):
        page.write_text("<head></head><body></body>", encoding="utf-8")
        tex.write_text("\\documentclass{article}", encoding="utf-8")
        _style.patch_html(page, style)
        _style.patch_latex(tex, style)
        assert ("inherit" in page.read_text(encoding="utf-8")) is changed
        assert tex.read_text(encoding="utf-8").startswith("\\PassOptionsToPackage{gray}{xcolor}") is changed


def test_a_web_page_in_each_style_leaves_the_notebook_as_it_was(tmp_path):
    path = tmp_path / "plate.ipynb"
    nbformat.write(_notebook("$$\\boxed{ 3{\\color{gray}{.0}}\\ \\mathrm{m} }$$"), path)
    before = path.read_bytes()
    pages = {}
    for style in ("current", "publication"):
        export_mod.export_html(filename=str(path), style=style)
        pages[style] = (tmp_path / "plate.html").read_text(encoding="utf-8")
    assert r"\boxed{ 3{\color{gray}{.0}}" in pages["current"]
    assert r"3.0\ \mathrm{m}" in pages["publication"] and r"\boxed{ 3" not in pages["publication"]
    assert path.read_bytes() == before
    assert sorted(f.name for f in tmp_path.iterdir() if f.is_file()) == ["plate.html", "plate.ipynb"]


@pytest.mark.parametrize("command", [["homework", "export"], ["assignments", "build"]])
def test_the_commands_take_a_style(command, tmp_path, capsys):
    from kilojoule.__main__ import main

    path = tmp_path / "a.ipynb"
    nbformat.write(_notebook("x"), path)
    try:
        code = main([*command, str(path), "--export-style", "publicaton"])
    except SystemExit as stopped:
        code = stopped.code
    said = "".join(capsys.readouterr())
    assert code and "Did you mean 'publication'" in said
