"""Versions of one problem (roadmap feature 22, step 2, D129-D132): the
`vary=` marker and `[vary]`, seeded drawing, the rewritten copy,
`[given …]` in the statement, `build --version` and `problems check`"""

import json
import math
import os
import random
import shutil
from pathlib import Path

import pytest

from kilojoule.problems import _vary
from kilojoule.problems._vary import (RunResult, Value, VaryError, check_versions, letters, make_version,
                                      parse_marker_spec, read_plan, rewrite)
from kilojoule.rubric._markers import parse_marker, strip_given
from kilojoule.units import Quantity


def _code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


def _md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def _raw(source):
    return {"cell_type": "raw", "metadata": {"format": "text/latex"}, "source": source}


STATEMENT = ("Water at $85^\\circ\\mathrm{C}$<!--[given T_0]--> flows in a $25\\ \\mathrm{mm}$<!--[given D]--> "
             "pipe of Air<!--[given fluid]-->.")
GIVENS = ("D = Quantity(25, 'mm')  #[vary=20..40 step=5]\n"
          "T_0 = Quantity(85, 'degC')  #[3 vary=60..90]\n"
          "fluid = 'Air'  #[vary=Air,Nitrogen]\n"
          "T_inf = Quantity(-5, 'degC')\n"
          "m = Quantity(0.35, 'kg')")
TOML = """schema = 1
id = "HT-0999"
title = "Pipe"
require = ["T_0 > T_inf + 20 delta_degC"]

[vary]
T_inf = "-10..0 step=5"
m = { values = [0.3, 0.35, 0.4], weights = [1, 0, 1] }
"""


def _problem(tmp_path, cells=None, toml=TOML, name="Pipe"):
    folder = tmp_path / name
    (folder / "Instructor").mkdir(parents=True)
    (folder / "figures").mkdir()
    (folder / "figures" / "pipe.svg").write_text("<svg/>")
    nb = {"cells": cells if cells is not None else [_md(STATEMENT), _code(GIVENS), _code("q = m*T_0  #[find]")],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    (folder / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    if toml is not None:
        (folder / "problem.toml").write_text(toml, encoding="utf-8")
    return folder


def _text(cell):
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


# ---------------------------------------------------------------- markers


def test_vary_marker_takes_a_range_a_list_or_text():
    assert parse_marker("[vary=20..40 step=5]").vary == "20..40"
    assert parse_marker("[vary=20..40 step=5]").step == "5"
    assert parse_marker("[vary=5,10,15,20]").vary == "5,10,15,20"  # its commas aren't token breaks
    assert parse_marker("[vary=Air,Nitrogen]").vary == "Air,Nitrogen"
    marked = parse_marker("[3 vary=1..2]")
    assert marked.kind == "points" and marked.vary == "1..2"
    assert parse_marker("[vary=1,2 step=1]") is None  # step goes with a range
    assert parse_marker("[step=5]") is None


def test_marker_specs():
    spec = parse_marker_spec("D", "20..40", "5")
    assert spec.choices() == ["20", "25", "30", "35", "40"]
    assert parse_marker_spec("x", "0.1..0.3", "0.05").choices() == ["0.10", "0.15", "0.20", "0.25", "0.30"]
    assert parse_marker_spec("V", "5,10,15", None).values == ("5", "10", "15")
    assert not parse_marker_spec("f", "Air,Nitrogen", None).numeric
    assert parse_marker_spec("T", "60..90", None).choices() is None
    for vary, step in (("40..20", None), ("1..2", "5"), ("1..2", "-1"), ("5", None), ("a..b", None),
                       ("1,2", "1")):
        with pytest.raises(VaryError):
            parse_marker_spec("x", vary, step)


def test_a_range_without_a_step_rounds_to_two_figures():
    spec = parse_marker_spec("T", "60..90", None)
    rng = random.Random(1)
    for _ in range(50):
        value = spec.draw(rng)
        assert 60 <= value.value <= 90 and len(value.text.replace(".", "").lstrip("0")) <= 2
    assert _vary._two_figures(0.03471) == "0.035"
    assert _vary._two_figures(123.4) == "120"
    assert _vary._two_figures(-0.0) == "0"


def test_toml_specs():
    spec = _vary._toml_spec("D", {"range": [20, 40], "step": 5}, "here")
    assert spec.choices()[-1] == "40" and spec.where == "here"
    spec = _vary._toml_spec("f", {"values": ["Air", "Nitrogen"], "labels": {"Nitrogen": "nitrogen"}}, "here")
    assert spec.value("Nitrogen").shown == "nitrogen"
    assert _vary._toml_spec("D", "20..40 step=5", "here").step == "5"
    assert _vary._toml_spec("V", [5, 10], "here").values == ("5", "10")
    spec = _vary._toml_spec("h", {"range": "10..1000", "distribution": "log"}, "here")
    assert spec.distribution == "log"
    for bad in ({"range": "1..2", "values": [1, 2]}, {"values": [1]}, {"values": [1, 2], "weights": [1]},
                {"range": "1..2", "weights": [1, 1]}, {"range": "0..2", "distribution": "log"},
                {"range": "1..2", "step": 0.5, "distribution": "log"}, {"range": "1..2", "colour": 3}, 7):
        with pytest.raises(VaryError):
            _vary._toml_spec("x", bad, "here")


def test_letters():
    assert letters(3) == ["B", "C", "D"]
    assert letters(2, start=25) == ["Z", "AA"]
    with pytest.raises(VaryError, match="build the problem folder itself"):
        _vary.check_letter("a")
    assert _vary.check_letter(" c ") == "C"


# ------------------------------------------------------------------- plan


def test_plan_reads_markers_and_problem_toml(tmp_path):
    plan = read_plan(_problem(tmp_path))
    assert plan.id == "HT-0999"
    assert sorted(plan.givens) == ["D", "T_0", "T_inf", "fluid", "m"]
    assert plan.givens["D"].a == Value(25.0, "25")
    assert plan.givens["T_inf"].a.text == "-5" and plan.givens["T_inf"].spec.where.startswith("problem.toml")
    assert plan.givens["fluid"].quote == "'"
    assert plan.require == ("T_0 > T_inf + 20 delta_degC",)
    assert any(".kilojoule-salt" in w for w in plan.warnings)


def test_plan_errors(tmp_path):
    twice = TOML + 'D = "1..2"\n'
    with pytest.raises(VaryError, match="give it once"):
        read_plan(_problem(tmp_path / "a", toml=twice))
    with pytest.raises(VaryError, match="no line of the notebook sets it"):
        read_plan(_problem(tmp_path / "b", toml=TOML + 'h = "1..2"\n'))
    with pytest.raises(VaryError, match="has 2 numbers"):
        read_plan(_problem(tmp_path / "c", cells=[_code("T = Quantity(20 + 273.15, 'K')  #[vary=1..2]")],
                           toml=None))
    with pytest.raises(VaryError, match="no varied givens"):
        read_plan(_problem(tmp_path / "d", cells=[_code("x = 1")], toml=None))
    with pytest.raises(VaryError, match="sets one given"):
        read_plan(_problem(tmp_path / "e", cells=[_code("x, y = 1, 2  #[vary=1,2]")], toml=None))


def test_sets_go_together(tmp_path):
    toml = """schema = 1
id = "HT-0998"
title = "Plate"

[[vary.sets]]
names = ["material", "epsilon"]
values = [["Aluminum", 0.09], ["Steel", 0.6], ["Brick", 0.93]]
labels = { Aluminum = "polished aluminum", Steel = "oxidized steel", Brick = "red brick" }
"""
    cells = [_md("A plate of polished aluminum<!--[given material]--> ($\\varepsilon = 0.09$<!--[given epsilon]-->)."),
             _code("material = 'Aluminum'\nepsilon = 0.09")]
    plan = read_plan(_problem(tmp_path, cells=cells, toml=toml))
    assert plan.givens["material"].a.shown == "polished aluminum"
    seen = set()
    for letter in letters(12):
        values = plan.draw(letter)
        row = (values["material"].text, values["epsilon"].text)
        assert row in {("Aluminum", "0.09"), ("Steel", "0.6"), ("Brick", "0.93")}
        seen.add(row)
    assert len(seen) > 1
    nb, warnings = rewrite(plan, {"material": Value("Steel", "Steel", "oxidized steel"),
                                  "epsilon": Value(0.6, "0.6")})
    assert _text(nb["cells"][0]).startswith("A plate of oxidized steel<!--[given material]--> ($\\varepsilon = 0.6$")
    assert "material = 'Steel'\nepsilon = 0.6" == _text(nb["cells"][1])
    assert warnings == []


# ------------------------------------------------------------------ draw


def test_draws_are_seeded(tmp_path):
    plan = read_plan(_problem(tmp_path))
    assert plan.draw("B") == plan.draw("B")
    assert plan.draw("B") != plan.draw("B", attempt=1) or plan.draw("C") != plan.draw("B")
    assert all(plan.draw(letter)["m"].text != "0.35" for letter in letters(20))  # its weight is 0
    salted = read_plan(_problem(tmp_path / "salted"))
    salted.salt = "secret"
    assert [salted.draw(L) for L in letters(5)] != [plan.draw(L) for L in letters(5)]


def test_salt_is_found_above(tmp_path):
    folder = _problem(tmp_path)
    path, made = _vary.make_salt(tmp_path)
    assert made and path == (tmp_path / ".kilojoule-salt").resolve()
    assert _vary.make_salt(folder) == (path, False)  # the one above is used
    plan = read_plan(folder)
    assert plan.salt == path.read_text().strip() and plan.salt_file == path
    assert not any(".kilojoule-salt" in w for w in plan.warnings)


# --------------------------------------------------------------- rewrite


def test_rewrite_writes_the_values_into_the_code_and_statement(tmp_path):
    cells = [_md(STATEMENT), _raw("A pipe $D = 25$~mm %[given D]\nends."), _code(GIVENS)]
    plan = read_plan(_problem(tmp_path, cells=cells))
    values = {"D": Value(30.0, "30"), "T_0": Value(72.0, "72"), "fluid": Value("Nitrogen", "Nitrogen"),
              "T_inf": Value(-10.0, "-10"), "m": Value(0.4, "0.4")}
    nb, warnings = rewrite(plan, values)
    assert _text(nb["cells"][0]) == ("Water at $72^\\circ\\mathrm{C}$<!--[given T_0]--> flows in a "
                                     "$30\\ \\mathrm{mm}$<!--[given D]--> pipe of Nitrogen<!--[given fluid]-->.")
    assert _text(nb["cells"][1]) == "A pipe $D = 30$~mm %[given D]\nends."
    assert _text(nb["cells"][2]) == ("D = Quantity(30, 'mm')\n"
                                     "T_0 = Quantity(72, 'degC')  #[3]\n"
                                     "fluid = 'Nitrogen'\n"
                                     "T_inf = Quantity(-10, 'degC')\n"
                                     "m = Quantity(0.4, 'kg')")
    assert warnings == []
    assert plan.nb["cells"][2]["source"] == GIVENS  # the source is left as it is


def test_rewrite_warns_of_values_left_in_the_text(tmp_path):
    cells = [_md("A $25\\ \\mathrm{mm}$ pipe, 25 mm across.<!--[given L]-->"), _code(GIVENS)]
    plan = read_plan(_problem(tmp_path, cells=cells))
    values = {**plan.version_a(), "D": Value(30.0, "30")}
    _, warnings = rewrite(plan, values)
    assert any("L isn't a varied given" in w for w in warnings)
    assert any(w.startswith("D: version A's value 25 is still in the text of cell 1") for w in warnings)
    cells = [_md("A pipe of 3 mm<!--[given D]-->."), _code(GIVENS)]
    plan = read_plan(_problem(tmp_path / "b", cells=cells))
    _, warnings = rewrite(plan, {**plan.version_a(), "D": Value(30.0, "30")})
    assert any("doesn't hold version A's value 25" in w for w in warnings)


def test_rewrite_warns_of_values_left_on_a_figure(tmp_path):
    cells = [_md("![pipe](figs/My%20Pipe.png) ![fin.png](attachment:fin.png)"), _raw("\\includegraphics[width=2in]{figs/duct.pdf} % figs/no.pdf"),
             _code(GIVENS)]
    folder = _problem(tmp_path, cells=cells)
    figs = (folder if folder.is_dir() else folder.parent) / "figs"
    figs.mkdir()
    # matplotlib draws labels as shapes, with the text in a comment
    (figs / "My Pipe.svg").write_text("<svg><!-- $D$ = 25$\\,$mm --><g/></svg>", encoding="utf-8")
    (figs / "duct.svg").write_text("<svg><text x='25'><tspan>L = 125 mm</tspan></text></svg>", encoding="utf-8")
    (figs / "fin.svg").write_text("<svg><!-- fin, 25 mm --></svg>", encoding="utf-8")
    plan = read_plan(folder)
    _, warnings = rewrite(plan, {**plan.version_a(), "D": Value(30.0, "30")})
    assert [w for w in warnings if "figure" in w] == [
        f"the figure {name} still shows version A's D = 25: take the value off it, draw it from the givens, or "
        "don't vary it" for name in ("My Pipe", "fin")]
    assert not any("figure" in w for w in rewrite(plan, plan.version_a())[1])


def test_strip_vary_keeps_the_rest_of_a_marker():
    assert _vary._strip_vary("#[vary=1..2 step=1]") == ""
    assert _vary._strip_vary("#[3 vary=1,2,3] the inlet") == "#[3] the inlet"
    assert _vary._strip_vary("#[vary=1..2] the inlet") == "# the inlet"
    assert _vary._strip_vary("#[box vary=Air,Nitrogen]") == "#[box]"


def test_exports_leave_out_vary_and_given():
    from kilojoule.assignments._solution import _clean_raw
    from kilojoule.assignments._student import _clean_code

    assert _clean_code("D = Quantity(25, 'mm')  #[vary=20..40 step=5]\nT = 3  #[box vary=1..2]", "", []) == \
        "D = Quantity(25, 'mm')\nT = 3  #[box]"
    assert _clean_raw("A pipe $D = 25$~mm %[given D]\n%[given T]\nends.") == "A pipe $D = 25$~mm\nends."
    assert strip_given("Air<!--[given fluid]--> at 100\\% %[given T[1]]") == "Air at 100\\%"


def test_banks_skip_versions(tmp_path):
    from kilojoule.problems._bank import problem_files

    folder = _problem(tmp_path)
    (folder / "Versions" / "B").mkdir(parents=True)
    (folder / "Versions" / "B" / "problem.toml").write_text(TOML)
    registered, _ = problem_files(tmp_path)
    assert registered == [folder / "problem.toml"]


# --------------------------------------------------------------- versions


def _runner(rejects=()):
    """A stand-in for running a version: rejects a draw whose T_0 is in
    `rejects`, and answers q = m*T_0"""
    calls = []

    def run(path, plan):
        nb = json.loads(Path(path).read_text(encoding="utf-8"))
        given = _text(nb["cells"][1])
        T_0 = float(given.split("T_0 = Quantity(")[1].split(",")[0])
        m = float(given.split("m = Quantity(")[1].split(",")[0])
        calls.append(T_0)
        if T_0 in rejects:
            return RunResult({"require": ["T_0 > T_inf + 20 delta_degC"]})
        return RunResult({}, {"q": {"base": m * T_0, "base_units": "kg*K", "units": "kg*K"}}, nb)

    run.calls = calls
    return run


def test_make_version_writes_the_folder(tmp_path):
    folder = _problem(tmp_path)
    run = _runner()
    version = make_version(folder, "B", runner=run)
    assert version.ok and version.folder == folder / "Versions" / "B"
    assert (version.folder / "figures" / "pipe.svg").is_file()  # the files the source reads
    assert not (version.folder / "problem.toml").exists()
    nb = json.loads(version.notebook.read_text(encoding="utf-8"))
    assert "vary=" not in _text(nb["cells"][1])
    record = (version.folder / "version.toml").read_text(encoding="utf-8")
    assert 'id = "HT-0999"' in record and 'version = "B"' in record and "[values]" in record
    assert f"D = {version.values['D'].text}" in record and 'fluid = "' in record
    assert version.describe().startswith("version B: D = ")


def test_rejected_draws_are_drawn_again(tmp_path):
    folder = _problem(tmp_path)
    plan = read_plan(folder)
    first = plan.draw("B")["T_0"].value
    run = _runner(rejects={first})
    version = make_version(folder, "B", runner=run, plan=plan)
    assert version.ok and version.values["T_0"].value != first
    assert version.attempts[0].causes == {"require": ["T_0 > T_inf + 20 delta_degC"]}
    assert "[[rejected]]" in (version.folder / "version.toml").read_text(encoding="utf-8")


def test_a_version_fails_when_every_draw_is_rejected(tmp_path):
    folder = _problem(tmp_path)
    always = _runner(rejects=set(float(x) for x in range(60, 91)))
    make_version(folder, "C", runner=_runner())
    assert (folder / "Versions" / "C" / "version.toml").is_file()
    version = make_version(folder, "C", runner=always, tries=3)
    assert not version.ok and len(version.attempts) == 3
    assert not (folder / "Versions" / "C" / "version.toml").exists()  # not the earlier draw's
    assert "no draw passed in 3 tries" in version.describe()


def test_a_draw_the_same_as_version_a_is_drawn_again(tmp_path):
    cells = [_code("V = Quantity(10, 'm/s')  #[vary=10,20]")]
    folder = _problem(tmp_path, cells=cells, toml=None)
    plan = read_plan(folder)
    for letter in letters(10):
        version = make_version(folder, letter, check=False, plan=plan)
        assert version.values["V"].text == "20"
        assert all(a.same_as_a for a in version.attempts[:-1])


def test_build_version(tmp_path, monkeypatch):
    from kilojoule.assignments import build_problem

    folder = _problem(tmp_path)
    monkeypatch.setattr(_vary, "run_version", lambda path, plan, **kw: RunResult())
    built = build_problem(folder, pdf=False, exports=False, version="B")
    assert built.problem.folder == (folder / "Versions" / "B").resolve()
    assert built.version.letter == "B"
    student = (folder / "Versions" / "B" / "Student" / "Pipe.ipynb").read_text(encoding="utf-8")
    assert "vary=" not in student and "[given" not in student
    assert built.report().startswith("Built version B of Pipe in Versions/B: D = ")
    assert not (folder / "Student").exists()  # the problem itself isn't built
    with pytest.raises(VaryError, match="version A is the notebook as written"):
        build_problem(folder, pdf=False, exports=False, version="A")


def test_build_version_that_fails(tmp_path, monkeypatch):
    from kilojoule.assignments import build_problem

    folder = _problem(tmp_path)
    monkeypatch.setattr(_vary, "run_version",
                        lambda path, plan, **kw: RunResult({"range": ["FormulaRangeWarning: Re > 1e5"]}))
    with pytest.raises(ValueError, match=r"no draw passed in 20 tries: a formula or property out of its range"):
        build_problem(folder, pdf=False, exports=False, version="B")


def test_check_versions_reports_rejections_and_givens_that_change_nothing(tmp_path):
    cells = [_md(STATEMENT), _code(GIVENS), _code("q = m*T_0  #[find]")]
    folder = _problem(tmp_path, cells=cells)
    # the source's saved answer, as a run saves it, for the givens' one-at-a-time runs
    nb = json.loads((folder / "Pipe.ipynb").read_text(encoding="utf-8"))
    nb["cells"][2]["outputs"] = [{"output_type": "display_data", "data": {"text/markdown": ""},
                                  "metadata": {"kilojoule": {"find": [
                                      {"target": "q", "value": {"base": 0.35 * 85, "base_units": "kg*K",
                                                                "units": "kg*K"}}]}}}]
    (folder / "Pipe.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    run = _runner(rejects={60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, 70.0})
    report = check_versions(folder, 8, runner=run)
    assert len(report.versions) == 8 and all(v.ok for v in report.versions)
    text = str(report)
    assert "Versions: 8 of 8 drawn" in text
    assert report.sensitivity["T_0"] is True and report.sensitivity["m"] is True
    assert report.sensitivity["D"] is False and "D" in report.unchanged  # q doesn't use D
    assert "varying D alone changes no answer" in text
    assert "a require line failed" in text  # the draws are seeded
    assert "T_0: rejected at" in text and ", below " in text  # T_0 <= 70 rejected, above it passed
    assert "D: rejected at" not in text  # D's values passed too
    assert not (folder / "Versions").exists()  # drawn in a scratch folder


# ------------------------------------------------------------ the kernel


def test_report_finds_answers_that_fail():
    from kilojoule.problems._vary import _TAG, report

    namespace = {"Quantity": Quantity, "T_s": Quantity(30, "degC"), "T_inf": Quantity(20, "degC"),
                 "p": Quantity(-3, "kPa"), "h": Quantity(float("nan"), "W/m**2/K"),
                 "Delta_T": Quantity(-10, "delta_degC"), "x": Quantity(1.2, "")}
    out = json.loads(report(namespace, ["p", "h", "Delta_T", "x", "missing"],
                            ["T_s > T_inf + 20 delta_degC", "T_s > T_inf", "T_s > nothing"])[len(_TAG):])
    assert [s.split(" = ")[0] for s in out["sign"]] == ["p", "x"]
    assert out["sign"][0].endswith("a pressure that isn't positive")
    assert out["sign"][1].endswith("a quality outside 0 to 1")
    assert [s.split(" = ")[0] for s in out["finite"]] == ["h"]
    assert out["solver"] == ["missing: not set (NameError)"]
    assert out["require"][0] == "T_s > T_inf + 20 delta_degC"
    assert out["require"][1].startswith("T_s > nothing: NameError")
    assert len(out["require"]) == 2


def test_watch_notes_range_warnings_and_showcalc_notes(monkeypatch):
    import warnings

    from kilojoule.formulas import _formula
    from kilojoule.formulas._formula import FormulaRangeWarning, RangeNote

    monkeypatch.setattr(_formula, "range_notes", _formula.range_notes)
    with warnings.catch_warnings():
        warnings.showwarning = lambda *args, **kwargs: None  # what watch() passes them on to, quietly
        _vary.watch()
        warnings.warn("Re_D = 5000 is outside", FormulaRangeWarning)
        warnings.warn("Re_D = 5000 is outside", FormulaRangeWarning)  # shown each time
        with _formula.range_notes() as collected:  # as %%showcalc collects them
            collected.append(RangeNote(None, (), {}, "Dittus-Boelter is used outside its range"))
    assert _vary._seen == ["FormulaRangeWarning: Re_D = 5000 is outside"] * 2 + [
        "FormulaRangeWarning: Dittus-Boelter is used outside its range"]
    _vary._seen.clear()


def test_require_lines_read_units():
    is_unit = lambda text: text in {"delta_degC", "m/s", "kPa"}  # noqa: E731
    assert _vary._require_code("T_s > T_inf + 20 delta_degC", is_unit) == \
        "T_s > T_inf + Quantity(20, 'delta_degC')"
    assert _vary._require_code("V < 2.5 m/s and p > 0 kPa", is_unit) == \
        "V < Quantity(2.5, 'm/s') and p > Quantity(0, 'kPa')"
    assert _vary._require_code("x > 1 and y", is_unit) == "x > 1 and y"


def _has_kernel():
    try:
        from jupyter_client.kernelspec import KernelSpecManager

        return "python3" in KernelSpecManager().find_kernel_specs()
    except Exception:
        return False


@pytest.mark.skipif(not _has_kernel(), reason="needs a python3 Jupyter kernel")
def test_run_version_in_a_kernel(tmp_path, monkeypatch):
    """A real run: the watch cell and report cell are taken out again,
    execution counts start from 1, and a failed require line and an
    error are found"""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(Path(_vary.__file__).parents[2]), os.environ.get("PYTHONPATH", "")]))
    cells = [_code("from kilojoule.units import Quantity\nV = Quantity(10, 'm/s')  #[vary=10,20]"),
             _code("print(V)"), _code("1/0 if V.magnitude > 15 else None")]
    toml = 'schema = 1\nid = "HT-0997"\ntitle = "V"\nrequire = ["V < 15 m/s"]\n'
    folder = _problem(tmp_path, cells=cells, toml=toml)
    plan = read_plan(folder)
    nb, _ = rewrite(plan, {"V": Value(20.0, "20")})
    path = tmp_path / "run.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    result = _vary.run_version(path, plan, timeout=120)
    assert set(result.causes) == {"error", "require"}
    assert result.causes["require"] == ["V < 15 m/s"]
    assert "ZeroDivisionError" in result.causes["error"][0]
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["cells"]) == 3
    assert [c["execution_count"] for c in saved["cells"]] == [1, 2, 3]
    assert "".join(saved["cells"][1]["outputs"][0]["text"]).startswith("20 ")
