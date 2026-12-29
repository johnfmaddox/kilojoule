# -*- coding: utf-8 -*-
"""Tests for kilojoule.rubric: the marker syntax, %%kilojoule's rubric
capture, building a problem rubric from a notebook, and combining/rendering
rubric files."""

import json
import shutil

import pytest

import kilojoule.display as kd
from kilojoule.rubric import combine_rubrics, parse_marker, render_rubric, write_rubric
from kilojoule.rubric._frontmatter import front_matter_value, split_front_matter
from kilojoule.rubric._markers import cell_hash, normalize_display, scan_code
from kilojoule.rubric._notebook import build_rubric, equation
from kilojoule.rubric._render import check_overwrite, has_scores


# ---------------------------------------------------------------- markers
@pytest.mark.parametrize(
    "text, kind, points, display, part, label",
    [
        ("[3] Diffuser exit temperature", "points", 3.0, None, None, "Diffuser exit temperature"),
        (" [1.5]", "points", 1.5, None, None, ""),
        ("[2 pts] label", "points", 2.0, None, None, "label"),
        ("[-] a note", "plain", None, None, None, "a note"),
        ("[+]", "append", None, None, None, ""),
        ("[3 rs @c] moved", "points", 3.0, "sr", "c", "moved"),
        ("[- @(b)]", "plain", None, None, "b", ""),
    ],
)
def test_parse_marker(text, kind, points, display, part, label):
    m = parse_marker(text)
    assert (m.kind, m.points, m.display, m.part, m.text) == (kind, points, display, part, label)


@pytest.mark.parametrize(
    "text",
    ["[kPa] Exit pressure", "[]", "[ ]", "[1/s]", "[c2, c1, c0], upper bar", "[K]",
     "[3 kPa]", "[degrees C]", "[W/m^2/K]", "plain comment", "T[1] = ..."],
)
def test_unit_annotations_and_plain_comments_are_not_markers(text):
    assert parse_marker(text) is None


def test_normalize_display():
    assert normalize_display("RS") == "sr"
    with pytest.raises(ValueError):
        normalize_display("sx")


SCAN_SOURCE = """\
x = 1  #[3] trailing
#[2] attaches through a plain comment
# plain comment
y = 2
#[1] standalone: a blank line follows

z = 3
#[4] standalone: another marker line follows
#[5] attaches
w = 4
#[+] [+] never attaches forward
v = 5
#[6] standalone: the next statement has its own marker
u = 6  #[7]
#[8] standalone: nothing follows
"""


def test_scan_code_attachment_rules():
    _, markers = scan_code(SCAN_SOURCE)
    got = [(int(m.marker.points) if m.marker.points else m.marker.kind, m.stmt, m.trailing) for m in markers]
    # statements: x=0, y=1, z=2, w=3, v=4, u=5
    assert got == [
        (3, 0, True),
        (2, 1, False),
        (1, None, False),
        (4, None, False),
        (5, 3, False),
        ("append", None, False),
        (6, None, False),
        (7, 5, True),
        (8, None, False),
    ]


# ------------------------------------------------------ display options
@pytest.mark.parametrize(
    "text, kind, points, options, label",
    [
        ("[hide]", None, None, (True, False, None), ""),
        ("[box]", None, None, (False, True, None), ""),
        ("[show=rs]", None, None, (False, False, "sr"), ""),
        ("[box, show=nr]", None, None, (False, True, "nr"), ""),
        ("[3 box] Heat added", "points", 3.0, (False, True, None), "Heat added"),
        ("[3 pts sr box]", "points", 3.0, (False, True, None), ""),
        ("[- @c hide]", "plain", None, (True, False, None), ""),
    ],
)
def test_markers_with_display_options(text, kind, points, options, label):
    m = parse_marker(text)
    assert (m.kind, m.points, (m.hide, m.box, m.show), m.text) == (kind, points, options, label)


@pytest.mark.parametrize(
    "text, says",
    [
        ("[3 bxo]", "`bxo` isn't a marker option"),
        ("[3 kPa]", "`kPa` isn't a marker option"),
        ("[show=x]", "show letters are s (symbolic), n (numbers substituted) and r (result)"),
        ("[3 show=r show=s]", "repeats `show=`"),
        ("[passes=0]", "needs a number of passes"),
        ("[passes=x]", "needs a number of passes"),
        ("[passes=2 passes=3]", "repeats `passes=`"),
        # a rubric item's options come after its points, - or +
        ("[box 3]", "starts with the item's points"),
        ("[hide sr]", "starts with the item's points"),
    ],
)
def test_a_comment_that_starts_like_a_marker_but_isnt_one_says_why(text, says):
    from kilojoule.rubric._markers import marker_problem

    assert parse_marker(text) is None
    assert says in marker_problem(text)


@pytest.mark.parametrize("text", ["[kPa]", "[]", "[c2, c1, c0]", "plain comment", "T[1] = ..."])
def test_an_ordinary_comment_has_no_problem(text):
    from kilojoule.rubric._markers import marker_problem

    assert marker_problem(text) is None


def test_display_option_words_are_not_units():
    """A unit comment such as `# [box]` must never be read as a marker"""
    from pint.errors import UndefinedUnitError

    from kilojoule.rubric._markers import _FLAGS
    from kilojoule.units import ureg

    for word in (*_FLAGS, "show", "passes"):
        with pytest.raises(UndefinedUnitError):
            ureg.parse_units(word)


OPTIONS_SOURCE = """\
x = 1  #[box]
#[3] attaches through an options line
#[show=sr]
y = 2
#[hide]
# plain comment
z = 3
#[box]

w = 4
v = 5  #[2 show=r]
#[show=n]
u = 6  #[show=sr]
"""


def test_markers_of_options_only_make_no_rubric_items():
    _, markers = scan_code(OPTIONS_SOURCE)
    # statements: x=0, y=1, z=2, w=3, v=4, u=5
    assert [(int(m.marker.points), m.stmt) for m in markers] == [(3, 1), (2, 4)]


def test_display_options_attach_to_their_statements():
    from kilojoule.rubric._markers import DisplayOptions, scan_options

    options, problems = scan_options(OPTIONS_SOURCE)
    assert options == {
        0: DisplayOptions(box=True),
        1: DisplayOptions(show="sr", details="", uncertainty=()),
        2: DisplayOptions(hide=True),  # through a plain comment line
        4: DisplayOptions(show="r", details="", uncertainty=()),  # from a rubric marker
        5: DisplayOptions(show="sr", details="", uncertainty=()),  # the later marker wins, with a warning
    }
    assert problems == [
        (8, "`#[box]`: its display options apply to no statement"),  # a blank line follows
        (13, "`show=sr` replaces `show=n` from an earlier marker"),
    ]


def test_rubric_export_skips_options_and_warns_about_broken_markers():
    nb = {"cells": [
        _md("# Problem"),
        _md("## (a) [3 points] Find the work.\n\n<!--[hide]-->\n<!--[3 bxo]-->"),
        _code("x = 1  #[hide]\ny = 2  #[2 bxo]\n"),
        _code("%%kilojoule\nz = 3  #[box]\n"),
    ]}
    build = build_rubric(nb, "p.ipynb")
    assert "hide" not in build.markdown
    warnings = "\n".join(build.warnings)
    assert "`<!--[3 bxo]-->` is read as an ordinary comment" in warnings
    assert "line 2: `#[2 bxo]` is read as an ordinary comment" in warnings
    only_in_showcalc = [w for w in build.warnings if "work only in %%kilojoule cells" in w]
    assert len(only_in_showcalc) == 2  # the Markdown [hide] and the plain cell's, not the %%kilojoule one
    assert "`<!--[hide]-->`" in only_in_showcalc[0] and "line 1: `#[hide]`" in only_in_showcalc[1]


# ------------------------------------------------------ tex. options
@pytest.mark.parametrize(
    "text, tex, kind, label",
    [
        (r'[tex.after="\quad\text{(cycle)}"]', {"after": r"\quad\text{(cycle)}"}, None, ""),
        # spaces, commas, brackets and backslashes are taken literally
        (r'[3 @b tex.before="\text{a, b [c]}" box] Heat', {"before": r"\text{a, b [c]}"}, "points", "Heat"),
        (r'[tex.symbolic="\dot m\,c_p (T_2 - T_1)", eq:w]', {"symbolic": r"\dot m\,c_p (T_2 - T_1)"}, None, ""),
        # single quotes, for a value with a double quote; no escapes
        (r"""[- tex.after='\text{"x"} \\']""", {"after": r'\text{"x"} \\'}, "plain", ""),
        (r'[tex.before="a" tex.after="b" tex.symbolic="c"]', {"before": "a", "after": "b", "symbolic": "c"}, None, ""),
        (r'[TEX.After="x"]rest', {"after": "x"}, None, "rest"),
    ],
)
def test_tex_options_take_quoted_latex(text, tex, kind, label):
    m = parse_marker(text)
    assert (m.tex, m.kind, m.text) == (tex, kind, label) and m.has_options


@pytest.mark.parametrize(
    "text, says",
    [
        (r'[tex.after="\quad]', "has no closing `\"`"),
        (r'[3 tex.after="\quad', "has no closing `\"`"),
        (r"[tex.after=\quad]", "needs its LaTeX in quotes"),
        ("[tex.after]", "needs its LaTeX in quotes"),
        ('[tex.middle="x"]', "`tex.middle=\"x\"` isn't a marker option"),
        ('[tex.after=""]', "has no LaTeX in its quotes"),
        ('[tex.after="  "]', "has no LaTeX in its quotes"),
        ('[tex.after="a"b]', "is followed by `b`"),
        ('[tex.after="a"[b]]', "is followed by `[`"),
        ('[tex.after="a" tex.after="b"]', "repeats `tex.after=`"),
        ('[show="sr"]', "only `note=` and the `tex.` options take a value in quotes"),
        ('[3 label="x"]', "only `note=` and the `tex.` options take a value in quotes"),
    ],
)
def test_a_malformed_tex_option_makes_an_ordinary_comment_that_says_why(text, says):
    from kilojoule.rubric._markers import marker_problem

    assert parse_marker(text) is None
    assert says in marker_problem(text)


@pytest.mark.parametrize(
    "text",
    ["[tex]", "[g/tex]", '[see "x"]', '[x="a]b"]', "[it's]", "[a [b] c]", '[kPa] "quoted"', "[x='open"],
)
def test_quotes_dont_make_an_ordinary_comment_a_marker(text):
    from kilojoule.rubric._markers import marker_problem

    assert parse_marker(text) is None and marker_problem(text) is None


def test_tex_is_a_unit_but_not_a_marker():
    """pint has tex (g/km), so only tex. with a dot starts a marker"""
    from kilojoule.units import ureg

    assert ureg.parse_units("tex")
    assert parse_marker("[tex]") is None


def test_tex_options_attach_and_combine():
    from kilojoule.rubric._markers import DisplayOptions, scan_options

    source = '#[tex.before="a"]\nx = 1  #[3 tex.after="b, [c]"] X\ny = 2  #[tex.after="d"]\n#[tex.after="e"]\n'
    options, problems = scan_options(source)
    assert options == {
        0: DisplayOptions(tex={"before": "a", "after": "b, [c]"}),
        1: DisplayOptions(tex={"after": "d"}),
    }
    assert problems == [(4, '`#[tex.after="e"]`: its display options apply to no statement')]
    options, problems = scan_options('#[tex.after="a"]\nx = 1  #[tex.after="b"]\n')
    assert options[0].tex == {"after": "b"} and "`tex.after=` replaces" in problems[0][1]


def test_a_quoted_marker_ends_a_line_of_code_or_an_equation():
    _, markers = scan_code('x = 1  #[3 tex.after="\\quad # not a comment"] X\n#= a = b  #[2 tex.symbolic="c = d"]\n')
    assert [(m.marker.points, m.marker.tex, m.stmt, m.equation) for m in markers] == [
        (3.0, {"after": "\\quad # not a comment"}, 0, None),
        (2.0, {"symbolic": "c = d"}, None, 2),
    ]


def test_tex_options_in_markdown_or_a_plain_cell_warn():
    nb = {"cells": [
        _md('## (a) [3 points] Find the work.\n\n<!--[3 tex.after="x"]-->'),
        _code('x = 1  #[tex.after="x"]\ny = 2  #[tex.after="x]\n'),
    ]}
    warnings = "\n".join(build_rubric(nb, "p.ipynb").warnings)
    assert warnings.count("work only in %%kilojoule cells") == 2
    assert "line 2: `#[tex.after=\"x]` is read as an ordinary comment" in warnings


def test_the_rubric_equation_has_tex_before_and_after():
    latex = {"lhs": "Q", "mid": "", "symbolic": "m c", "numeric": "2 \\cdot 4", "result": "8",
             "complex": True, "before": "\\text{A}", "after": "\\quad(\\ast)"}
    assert equation(latex, "sr") == ("$\\text{A} Q = m c = 8 \\quad(\\ast)$", False)
    math, multiline = equation(latex, "snr")
    assert multiline and math.startswith("$\\begin{aligned} \\text{A} Q &= m c")
    assert math.endswith("&= 8 \\quad(\\ast) \\end{aligned}$")
    assert equation({**latex, "symbolic": "", "numeric": "", "result": ""}, "snr")[0] == "$\\text{A} Q \\quad(\\ast)$"


def test_showcalc_puts_tex_in_the_rubric_item(monkeypatch):
    source = 'c = a + b  #[2 tex.symbolic="\\alpha + \\beta" tex.after="\\quad(1)"] Sum\n#= y = a  #[1 tex.before="B"] Eq\n'
    _, payload = _showcalc(source, monkeypatch)
    calc, eq = payload["items"]
    assert calc["latex"]["symbolic"] == "\\alpha + \\beta" and calc["latex"]["after"] == "\\quad(1)"
    assert "before" not in calc["latex"]
    assert eq["math"].startswith("B y &=")
    # without tex. options the saved parts have no more keys
    _, payload = _showcalc("c = a + b  #[2] Sum\n", monkeypatch)
    assert set(payload["items"][0]["latex"]) == {"lhs", "mid", "symbolic", "numeric", "result", "complex"}


# ------------------------------------------------------- %%kilojoule capture
def _showcalc(source, monkeypatch, **kwargs):
    """Run Calculations on `source`, returning (markdown, rubric payload)"""
    shown = []
    monkeypatch.setattr(kd, "display", lambda obj, **kw: shown.append((obj, kw)))
    kd.Calculations(namespace={"a": 2.0, "b": 3.0}, input_string=source, **kwargs)
    obj, kw = shown[-1]
    payload = kw.get("metadata", {}).get("kilojoule", {}).get("rubric")
    return obj.data, payload


SHOWCALC_SOURCE = """\
# plain comment
#[2] Sum
c = a + b
d = c * a  #[3 s]
e = d - 1  #[+]
"text shown in both"  #[-]
#[1] rubric-only note

f = 5.0
"""


def test_showcalc_records_rubric_items(monkeypatch):
    _, payload = _showcalc(SHOWCALC_SOURCE, monkeypatch)
    assert payload["source_sha1"] == cell_hash(SHOWCALC_SOURCE)
    items = payload["items"]
    assert [(it["kind"], it["points"], it["label"]) for it in items] == [
        ("points", 2.0, "Sum"),
        ("points", 3.0, ""),
        ("append", None, ""),
        ("plain", None, ""),
        ("points", 1.0, "rubric-only note"),
    ]
    assert items[0]["display"] == "snr"  # the cell's default (progression on)
    assert items[1]["display"] == "s"  # the marker's own letters win
    assert items[0]["latex"]["result"].strip() == "5.0"
    assert items[3]["text"] == "text shown in both"
    assert "latex" not in items[4] and "text" not in items[4]


SUMMARY_SOURCE = """\
Summary(['T_1', 'T_2', 'p_1'], n_col=2, style='box')  #[2] Key results
Quantities(['p_1'])  #[-]
Summary([])  #[-]
"""


def _summary_payload(monkeypatch):
    from kilojoule.units import Quantity

    shown = []
    monkeypatch.setattr(kd, "display", lambda obj, **kw: shown.append((obj, kw)))
    namespace = {
        "T_1": Quantity(300.0, "K"), "T_2": Quantity(600.0, "K"), "p_1": Quantity(100.0, "kPa"),
        "Summary": kd.Summary, "Quantities": kd.Quantities,
    }
    kd.Calculations(namespace=namespace, input_string=SUMMARY_SOURCE)
    obj, kw = shown[-1]
    return obj.data, kw["metadata"]["kilojoule"]["rubric"]


def test_showcalc_marked_summary_records_its_values(monkeypatch):
    _, payload = _summary_payload(monkeypatch)
    summary, quantities, empty = payload["items"]
    rows = summary["math"].split(" \\\\ ")
    assert len(rows) == 2  # three entries at n_col=2
    assert rows[0].count("&=") == 2 and rows[1].count("&=") == 1
    assert "300" in rows[0] and "100" in rows[1]
    assert "boxed" not in summary["math"]  # the rubric shows the values unboxed
    assert "warning" not in summary
    assert quantities["math"].count("&=") == 1
    assert "no quantities to show" in empty["warning"]


def test_build_rubric_lists_summary_block_under_its_label(monkeypatch):
    markdown, payload = _summary_payload(monkeypatch)
    output = {"output_type": "display_data", "data": {"text/markdown": markdown},
              "metadata": {"kilojoule": {"rubric": payload}}}
    nb = {"cells": [
        _md("# Problem"),
        _md("## (a) [2 points] Find the states."),
        _code(f"%%kilojoule\n{SUMMARY_SOURCE}", [output]),
    ]}
    body = build_rubric(nb, "p.ipynb").markdown
    assert "- [ / 2] Key results:\n  $\\begin{aligned}[t] " in body
    assert " \\end{aligned}$\n- $\\begin{aligned}[t] " in body  # no label: the block starts the item


def test_showcalc_display_defaults(monkeypatch):
    _, payload = _showcalc(SHOWCALC_SOURCE, monkeypatch, progression=False)
    assert payload["items"][0]["display"] == "sr"
    _, payload = _showcalc(SHOWCALC_SOURCE, monkeypatch, rubric="r")
    assert payload["items"][0]["display"] == "r"
    assert payload["items"][1]["display"] == "s"


def test_show_option_sets_the_rubric_display_like_the_cell_display(monkeypatch):
    from kilojoule.rubric import _markers

    monkeypatch.setattr(_markers, "default_display", None)
    source = "c = a + b  #[2 show=r]\nd = c * a  #[3 sr show=r]\n#[show=n]\ne = d - 1  #[1]\n"
    _, payload = _showcalc(source, monkeypatch)
    assert [it["display"] for it in payload["items"]] == ["r", "sr", "n"]
    _, payload = _showcalc(source, monkeypatch, rubric="snr")  # --rubric is more specific
    assert [it["display"] for it in payload["items"]] == ["snr", "sr", "snr"]


def test_a_hidden_marked_calculation_is_still_in_the_rubric(monkeypatch):
    markdown, payload = _showcalc("c = a + b  #[2 hide] Sum\nd = c * a\n", monkeypatch)
    assert "c &=" not in markdown and "d &=" in markdown
    (item,) = payload["items"]
    assert item["label"] == "Sum" and item["latex"]["result"].strip() == "5.0"


def test_a_marked_if_makes_one_item_of_what_it_showed(monkeypatch):
    source = "if b > a:  #[2] Larger\n    c = b - a\n    'checked'\nelse:\n    c = a - b\n"
    _, payload = _showcalc(source, monkeypatch)
    (item,) = payload["items"]
    assert [list(step) for step in item["steps"]] == [["text"], ["latex"], ["text"]]
    assert item["steps"][0]["text"] == "Since $b = 3.0 > a = 2.0$:"
    nb = {"cells": [_md("# P"), _md("## (a) [2 points] Compare."), _showcalc_cell(source, monkeypatch)]}
    body = build_rubric(nb, "p.ipynb").markdown
    assert "- [ / 2] Larger: Since $b = 3.0 > a = 2.0$: $\\begin{aligned} c &= b - a \\\\ " in body
    assert "&= 1.0 \\end{aligned}$; checked" in body


@pytest.mark.parametrize(
    "text, passes, kind",
    [("[passes=8]", 8, None), ("[passes=ALL]", "all", None), ("[3 passes=2] Loop", 2, "points")],
)
def test_a_marker_sets_the_passes_shown(text, passes, kind):
    m = parse_marker(text)
    assert (m.passes, m.kind) == (passes, kind)


def test_a_marked_for_makes_one_item_of_its_lines(monkeypatch):
    source = "y = {}\nfor i in range(1, 4):  #[2] Squares\n    y[i] = i**2\n"
    _, payload = _showcalc(source, monkeypatch)
    (item,) = payload["items"]
    (step,) = item["steps"]
    assert step["math"].replace(" ", "").startswith("{y}_{i}&={i}^{2}\\qquadi=1,\\ldots,3\\\\{y}_{1}&=")
    nb = {"cells": [_md("# P"), _md("## (a) [2 points] Do it."), _showcalc_cell(source, monkeypatch)]}
    body = build_rubric(nb, "p.ipynb").markdown
    assert "- [ / 2] Squares:\n" in body  # the lines below the label
    assert "$\\begin{aligned}[t] {y}_{ i }" in body


def test_notebook_wide_rubric_display(monkeypatch):
    from kilojoule.rubric import _markers, set_rubric_display

    monkeypatch.setattr(_markers, "default_display", None)  # restored after the test
    set_rubric_display("rs")
    assert _markers.default_display == "sr"
    _, payload = _showcalc(SHOWCALC_SOURCE, monkeypatch)  # progression on
    assert payload["items"][0]["display"] == "sr"  # notebook setting beats the cell's own display
    assert payload["items"][1]["display"] == "s"  # the marker's own letters still win
    _, payload = _showcalc(SHOWCALC_SOURCE, monkeypatch, rubric="r")
    assert payload["items"][0]["display"] == "r"  # and so does the cell's --rubric
    set_rubric_display()
    _, payload = _showcalc(SHOWCALC_SOURCE, monkeypatch)
    assert payload["items"][0]["display"] == "snr"  # back to matching the cell
    with pytest.raises(ValueError):
        set_rubric_display("sx")


def test_showcalc_without_markers_has_no_rubric_metadata(monkeypatch):
    _, payload = _showcalc("c = a + b  # just a comment\n", monkeypatch)
    assert payload is None


def test_showcalc_comments_hide_marker_lines(monkeypatch):
    markdown, _ = _showcalc(SHOWCALC_SOURCE, monkeypatch, comments=True)
    assert "plain comment" in markdown
    assert "[2]" not in markdown and "rubric-only note" not in markdown


def test_showcalc_rubric_magic_flag():
    from IPython.core.magic_arguments import parse_argstring
    from kilojoule.magics import KilojouleMagics

    args = parse_argstring(KilojouleMagics.kilojoule, "--no-progression --rubric sr")
    assert args.rubric == "sr" and args.progression is False


def test_subscripted_index_base_compiles_in_latex():
    # {\dot{m}_{a}}_{10} is "! Double subscript." in LaTeX; the {} prevents it
    assert kd.subscript_base(r"\dot{m}_{a}") == r"\dot{m}_{a}{}"
    assert kd.subscript_base("T") == "T"


# --------------------------------------------------------------- equations
def test_equation_stages_and_layout():
    latex = {"lhs": "x", "mid": "", "symbolic": "a + b", "numeric": "1 + 2", "result": "3", "complex": True}
    math, multiline = equation(latex, "snr")
    assert multiline and math == r"$\begin{aligned} x &= a + b \\ &= 1 + 2 \\ &= 3 \end{aligned}$"
    assert equation(latex, "sr") == ("$x = a + b = 3$", False)
    assert equation(latex, "r") == ("$x = 3$", False)
    same = dict(latex, numeric="a + b")  # a stage equal to the previous one is skipped
    assert equation(same, "snr") == ("$x = a + b = 3$", False)
    chained = dict(latex, mid="y = ")
    assert equation(chained, "r") == ("$x = y = 3$", False)


# ------------------------------------------------------- notebook -> rubric
def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text, outputs=()):
    return {"cell_type": "code", "metadata": {}, "outputs": list(outputs), "source": text, "execution_count": None}


def _showcalc_cell(body, monkeypatch, magic="%%kilojoule"):
    markdown, payload = _showcalc(body, monkeypatch)
    output = {"output_type": "display_data", "data": {"text/markdown": markdown},
              "metadata": {"kilojoule": {"rubric": payload}}}
    return _code(f"{magic}\n{body}", [output])


def _notebook(monkeypatch):
    return {"cells": [
        _md("# Pump Problem"),
        _md("# *Section A*"),
        _md("## (a) [10 points] Determine the sum. <!--[6] Sum-->"),
        _showcalc_cell("c = a + b  #[2] Sum\nd = c * a  #[3]\n#[+] Accept 9.9-10.1\n", monkeypatch),
        _md("## (b) Paper part\n<!--\n[2] hidden one\nnot a marker\n[3] hidden two\n-->\n- Visible step <!--[1]-->"),
        _code("#[2 @a] moved to (a)\n\nx = 1\n"),
        _md("## (b) [4] duplicate"),
        _md("## (d) skipped (c)"),
        _md("# *Summary*"),
    ]}


def test_build_rubric_structure(monkeypatch):
    build = build_rubric(_notebook(monkeypatch), "pump.ipynb")
    md = build.markdown
    front, body = split_front_matter(md)
    assert front_matter_value(front, "title") == "Pump Problem"
    assert front_matter_value(front, "generated-by") == "kilojoule.export_rubric"
    assert "#### *Section A*" in body
    assert "*Summary*" not in body  # sections without parts are dropped
    assert "##### (a) ( / 6 ) Sum" in body  # hidden marker: points and short title
    # a complex expression with all three stages: label line, then the rows
    assert "- [ / 2] Sum:\n  $\\begin{aligned} c &= a + b \\\\ &= 2.0" in body
    assert "&= 5.0 \\end{aligned}$" in body
    assert "- [ / 3] $\\begin{aligned} d &= c  \\cdot  a" in body  # no label: rows start the item
    assert "  Accept 9.9-10.1" in body
    assert "- [ / 2] moved to (a)" in body  # @a moved it from (b) into (a)
    assert body.index("moved to (a)") < body.index("##### (b) ( / 6 ) Paper part")
    assert "- [ / 2] hidden one\n- [ / 3] hidden two\n- [ / 1] Visible step" in body
    assert "not a marker" not in body
    assert build.parts == [("a", 6.0), ("b", 6.0), ("b", 4.0), ("d", 0.0)]
    warnings = "\n".join(build.warnings)
    assert "part (a): items add up to 7 but its heading says 6" in warnings
    assert "shows [10] but its hidden marker says [6]" in warnings
    assert "part (b) appears more than once" in warnings
    assert "part (d) follows (b); is (c) missing?" in warnings
    assert "part (d) has no points" in warnings


def test_build_rubric_flags_stale_and_unrun_cells(monkeypatch):
    nb = _notebook(monkeypatch)
    nb["cells"][3]["source"] += "# edited after running\n"
    nb["cells"].append(_code("%%kilojoule\ny = a  #[1]\n"))  # never run
    warnings = "\n".join(build_rubric(nb, "pump.ipynb").warnings)
    assert "cell 4: the cell was edited after it last ran" in warnings
    assert "cell 10: has rubric markers but no saved results" in warnings


def test_build_rubric_prefers_this_sessions_results(monkeypatch):
    nb = _notebook(monkeypatch)
    body = "c = a + b  #[2] Sum\nd = c * a  #[3]\n#[+] Accept 9.9-10.1\n"
    fresh = json.loads(json.dumps(nb["cells"][3]["outputs"][0]["metadata"]["kilojoule"]["rubric"]))
    fresh["items"][0]["label"] = "Fresh label"
    md = build_rubric(nb, "pump.ipynb", session_runs={cell_hash(body): [fresh]}).markdown
    assert "Fresh label" in md


# ------------------------------------------------------------- rubric files
def test_check_overwrite(tmp_path):
    path = tmp_path / "r.md"
    path.write_text("# hand-made rubric\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="wasn't written by kilojoule"):
        check_overwrite(path)
    check_overwrite(path, overwrite=True)
    generated = "---\ngenerated-by: kilojoule.export_rubric\n---\n##### (a) ( / 5 ) T\n- [ / 5] x\n"
    path.write_text(generated, encoding="utf-8")
    check_overwrite(path)  # blank generated rubric: fine to replace
    path.write_text(generated.replace("[ / 5]", "[4 / 5]"), encoding="utf-8")
    assert has_scores(path.read_text(encoding="utf-8"))
    with pytest.raises(FileExistsError, match="scores typed into it"):
        check_overwrite(path)


def test_write_rubric(tmp_path, monkeypatch):
    nb_path = tmp_path / "Pump.ipynb"
    nb_path.write_text(json.dumps(_notebook(monkeypatch)), encoding="utf-8")
    result = write_rubric(nb_path)
    assert result.markdown == tmp_path / "Pump-Rubric.md"
    assert "##### (a) ( / 6 ) Sum" in result.markdown.read_text(encoding="utf-8")
    assert "Pump Problem: 16 points" in result.report()


def _problem_rubric(tmp_path, name, title, points):
    path = tmp_path / name / f"{name}-Rubric.md"
    path.parent.mkdir()
    path.write_text(
        f"---\ntitle: '{title}'\nauthor: student_name\ngenerated-by: kilojoule.export_rubric\n---\n\n"
        f"##### (a) ( / {points} ) Part\n\n- [ / {points}] Item\n",
        encoding="utf-8",
    )
    return path


def _manifest(tmp_path):
    _problem_rubric(tmp_path, "P1", "Brayton cycle", 10)
    _problem_rubric(tmp_path, "P2", "Psychrometrics: mixing", 15)
    manifest = tmp_path / "Exam-Rubric.md"
    manifest.write_text(
        "---\ntitle: ME321 - Fall 2026 - Final Exam\nauthor: student_name\nproblems:\n"
        "  - P1/P1-Rubric.md\n  - P2/P2-Rubric.md\n---\n\nIntro text.\n",
        encoding="utf-8",
    )
    return manifest


def test_combine_rubrics(tmp_path):
    manifest = _manifest(tmp_path)
    out = tmp_path / "Exam-Combined.md"
    text = combine_rubrics(manifest, output=out)
    front, body = split_front_matter(text)
    assert front_matter_value(front, "title") == "ME321 - Fall 2026 - Final Exam"
    assert front_matter_value(front, "problems") is None
    assert front_matter_value(front, "generated-by") == "kilojoule.combine_rubrics"
    assert body.index("Intro text.") < body.index("## Problem 1: Brayton cycle")
    assert "## Problem 2: Psychrometrics: mixing" in body
    assert out.read_text(encoding="utf-8") == text
    out.write_text(text.replace("[ / 10]", "[8 / 10]"), encoding="utf-8")
    with pytest.raises(FileExistsError):
        combine_rubrics(manifest, output=out)


def test_assignment_lists_notebooks_and_finds_their_rubrics(tmp_path):
    manifest = _manifest(tmp_path)
    (tmp_path / "P1" / "P1.ipynb").write_text("{}", encoding="utf-8")
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("P1/P1-Rubric.md", "P1/P1.ipynb"),
                        encoding="utf-8")
    assert "## Problem 1: Brayton cycle" in combine_rubrics(manifest)
    (tmp_path / "P1" / "P1-Rubric.md").unlink()
    with pytest.raises(FileNotFoundError, match="export_rubric"):
        combine_rubrics(manifest)


def test_old_rubrics_list_says_how_to_convert(tmp_path):
    manifest = _manifest(tmp_path)
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("problems:", "rubrics:"), encoding="utf-8")
    with pytest.raises(ValueError, match="has `problems:`"):
        combine_rubrics(manifest)


def test_combine_rubrics_author_replaces_student_name_placeholder(tmp_path):
    manifest = _manifest(tmp_path)
    text = combine_rubrics(manifest, author="O'Brien, Pat")
    front, _ = split_front_matter(text)
    assert front_matter_value(front, "author") == "O'Brien, Pat"
    assert "student_name" not in front
    # stays where it was, between the title and generated-by
    keys = [line.split(":")[0] for line in front.splitlines()]
    assert keys == ["title", "author", "generated-by"]
    # without author=, the placeholder is kept for render_rubric to blank out
    front, _ = split_front_matter(combine_rubrics(manifest))
    assert front_matter_value(front, "author") == "student_name"


def test_combine_rubrics_author_added_when_manifest_has_none(tmp_path):
    manifest = _manifest(tmp_path)
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("author: student_name\n", ""),
        encoding="utf-8",
    )
    front, _ = split_front_matter(combine_rubrics(manifest, author="Doe, Jane"))
    assert front_matter_value(front, "author") == "Doe, Jane"


def test_cli_combine_author(tmp_path):
    from kilojoule.rubric.__main__ import main

    manifest = _manifest(tmp_path)
    out = tmp_path / "Doe.md"
    assert main(["combine", str(manifest), "-o", str(out), "--author", "Doe, Jane"]) == 0
    front, _ = split_front_matter(out.read_text(encoding="utf-8"))
    assert front_matter_value(front, "author") == "Doe, Jane"


def test_cli_export_and_combine(tmp_path, monkeypatch, capsys):
    from kilojoule.rubric.__main__ import main

    nb_path = tmp_path / "Pump.ipynb"
    nb_path.write_text(json.dumps(_notebook(monkeypatch)), encoding="utf-8")
    assert main(["export", str(nb_path)]) == 0
    assert "Wrote Pump-Rubric.md" in capsys.readouterr().out
    (tmp_path / "Pump-Rubric.md").write_text("# hand-made\n", encoding="utf-8")
    assert main(["export", str(nb_path)]) == 1  # refuses to replace it
    assert "wasn't written by kilojoule" in capsys.readouterr().err
    manifest = _manifest(tmp_path)
    assert main(["combine", str(manifest)]) == 0
    assert (tmp_path / "Exam-Rubric-Combined.md").exists()


@pytest.mark.skipif(
    not (shutil.which("pandoc") and shutil.which("pdflatex")), reason="needs pandoc and pdflatex"
)
def test_render_rubric_problem_and_assignment(tmp_path):
    manifest = _manifest(tmp_path)
    pdf, warnings = render_rubric(tmp_path / "P1" / "P1-Rubric.md", author="Last, First")
    assert pdf.exists() and pdf.stat().st_size > 1000 and warnings == []
    pdf, _ = render_rubric(manifest)
    assert pdf == manifest.with_suffix(".pdf") and pdf.exists()


def test_a_marked_while_makes_one_item_of_its_lines(monkeypatch):
    source = "x = 1.0\nwhile x < 20:  #[2] Doubling\n    x = 2*x\n"
    _, payload = _showcalc(source, monkeypatch)
    (item,) = payload["items"]
    assert item["label"] == "Doubling"
    (step,) = item["steps"]
    assert "after 5 passes" in step["math"]
