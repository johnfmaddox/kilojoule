"""The math in the formula library's texts: found in the plain text of
the files, and set as LaTeX where it's shown as Markdown"""

import re

import pytest

from kilojoule import formulas
from kilojoule._params import params
from kilojoule.formulas import _texts

FORMULAS = [formulas.get(name) for name in formulas.ids()]


def read(text, *symbols, ids=()):
    return _texts.markdown(text, symbols, formulas=ids)


def plain(markdown):
    """What isn't math or code"""
    return re.sub(r"\$[^$]*\$|`[^`]*`", "§", markdown)


@pytest.mark.parametrize("text, markdown", [
    ("the film temperature, T_f = (T_s + T_inf)/2.", r"the film temperature, $T_{f} = (T_{s} + T_{\infty})/2$."),
    ("Re = rho V D/mu based on D", r"$\mathrm{Re} = \rho\,V\,D/\mu$ based on $D$"),
    ("0.6 <= Pr <= 160", r"$0.6 \le \mathrm{Pr} \le 160$"),
    ("the Pr**0.4 factor, or x^(1/3)", r"the $\mathrm{Pr}^{0.4}$ factor, or $x^{1/3}$"),
    ("a slab of 2L", "a slab of $2L$"),
    ("2a by 2b, a*b/2 of it", r"$2a$ by $2b$, $a\,b/2$ of it"),
    ("exp(-x sqrt(omega/(2 alpha)))", r"$\exp(-x\,\sqrt{\omega/(2\,\alpha)})$"),
    ("(E + |E - S|)/2", r"$(E + \lvert E - S \rvert)/2$"),
    ("at x = +L and x = -L", "at $x = +L$ and $x = -L$"),
    ("as Bi goes to 0, k = inf", r"as $\mathrm{Bi}$ goes to 0, $k = \infty$"),
    ("d2theta/dx2 = m^2 theta", r"$\mathrm{d}^2 \theta/\mathrm{d} x^2 = m^{2}\,\theta$"),
    ("theta* of the slab, and theta*^2", r"$\theta^*$ of the slab, and ${\theta^*}^{2}$"),
    ("q''_s from the wall", "$q''_{s}$ from the wall"),
    ("It gives 48/11 = 4.36, as 1/7 of it does", "It gives $48/11 = 4.36$, as 1/7 of it does"),
    ("p-v-T data in the x-direction", "$p$-$v$-$T$ data in the $x$-direction"),
])
def test_math_is_found_and_set_as_its_written(text, markdown):
    assert read(text) == markdown


@pytest.mark.parametrize("text", [
    "A fin with a tip that is insulated", "Newton's law, I think", "a 2-D plate", "a U-tube or the U.S. atmosphere",
    "one pass (TEMA E), an E shell", "well-mixed and/or unmixed", "Use tables, e.g. those of 1976.", "We found no data",
    "That one is what a reader needs", "6.5 K per kilometer", "gases A and B",
    "the solution of Le Fevre",
])
def test_words_are_left_alone(text):
    assert read(text) == text


@pytest.mark.parametrize("text, markdown", [
    ("fluxes of 70 kg/m^2/s", r"fluxes of 70 $\mathrm{kg/m^{2}/s}$"),
    ("h in W/m^2/K", r"$h$ in $\mathrm{W/m^{2}/K}$"),
    ("with R = 287 J/kg/K", r"with $R = 287\ \mathrm{J/kg/K}$"),
    ("T_s = 300 K here", r"$T_{s} = 300\ \mathrm{K}$ here"),
    ("near 20 C", r"near 20 ${}^{\circ}\mathrm{C}$"),
])
def test_units_are_upright(text, markdown):
    assert read(text) == markdown


def test_a_formulas_own_symbols_are_symbols_whatever_they_look_like():
    assert read("the width a is that of a wall", "a") == "the width $a$ is that of a wall"
    assert read("the ratio of heads, 1/ratio", "ratio") == r"the ratio of heads, $1/\mathrm{ratio}$"  # a word, then a symbol
    assert read("m = sqrt(h P/(k A_c))", "m") == r"$m = \sqrt{h\,P/(k\,A_{c})}$"  # not meters


def test_other_formulas_are_code_and_their_calls_math():
    ids = {"fin_efficiency", "haaland", "gnielinski"}
    assert read("from fin_efficiency (haaland) or Haaland's", ids=ids) == "from `fin_efficiency` (`haaland`) or Haaland's"
    assert read('evaluate("NTU", ...) gives NTU') == r'`evaluate("NTU", ...)` gives $\mathrm{NTU}$'


def test_an_author_has_the_last_word():
    assert read(r"with $T_{\rm sat}$ and `T_s*2`, T_s") == r"with $T_{\rm sat}$ and `T_s*2`, $T_{s}$"


def test_text_that_isnt_math_is_escaped_for_markdown():
    assert read("a note* and two_words_here") == r"a note\* and `two_words_here`"
    assert _texts.escaped("T_s*2 is $T_s$ or `T_s`") == r"T\_s\*2 is $T_s$ or `T_s`"


@pytest.mark.parametrize("units, latex", [
    ("W/m^2/K", r"\mathrm{W/m^{2}/K}"), ("W/m**2", r"\mathrm{W/m^{2}}"), ("m^2*K/W", r"\mathrm{m^{2} \cdot K/W}"),
    ("W*s^0.5/m^2/K", r"\mathrm{W \cdot s^{0.5}/m^{2}/K}"), ("degC", r"\mathrm{^{\circ}C}"),
    ("1/um", r"\mathrm{1/\mu{}m}"), ("%", r"\mathrm{\%}"), ("m s^-1", r"\mathrm{m\,s^{-1}}"),
])
def test_units_as_latex(units, latex):
    assert _texts.units_latex(units) == latex


# --------------------------------------------------------------- a formula


def made(**fields):
    return formulas.Formula("mine", **{"name": "Mine", "kind": "model", "equation": "q = h*A_s", "output": "q", "symbols": {
        "q": {"units": "W"}, "h": {"units": "W/m^2/K", "quantity": "h_c of the wall", "latex": r"\bar{h}"},
        "A_s": {"units": "m^2"}}, **fields})


def test_every_text_of_a_formula_is_read():
    f = made(name="Mine, C_max mixed", description="q over A_s", note="h > 0", instructions="Use h*A_s",
             assumptions=["constant h"], aliases=["the T_s form"])
    text = f.markdown()
    for part in (r"**Mine, $C_{\mathrm{max}}$ mixed**", "$q$ over $A_{s}$", r"$\bar{h} > 0$", r"Use $\bar{h}\,A_{s}$",
                 r"**Assumes:** constant $\bar{h}$", r"$h_{c}$ of the wall", r"$\mathrm{W/m^{2}/K}$"):
        assert part in text
    shown = f._shown()
    assert shown.lead == r"Mine, $C_{\mathrm{max}}$ mixed"
    assert shown.after == r"where $\bar{h}$ is $h_{c}$ of the wall. $\bar{h} > 0$."


def test_the_plain_text_is_kept_where_its_plain():
    f = made(note="q = h*A_s for T_s")
    assert f.note == "q = h*A_s for T_s"
    code = formulas.get("hilpert").code()
    assert "T_f = (T_s + T_inf)/2" in code and "$" not in code


def test_a_notebooks_formula_doesnt_load_the_library(monkeypatch):
    from kilojoule.formulas._sets import library

    monkeypatch.setattr(library, "_sets", None)
    made(note="q = h*A_s")._shown()
    assert library._sets is None


def test_the_setting_for_inverse_functions_is_for_the_texts_too():
    text = "the Mach angle, arcsin(1/Ma_1)"
    assert read(text) == r"the Mach angle, $\sin^{-1}(1/\mathrm{Ma}_{1})$"
    with params.context(display={"inverse_functions": "arc"}):
        assert read(text) == r"the Mach angle, $\arcsin(1/\mathrm{Ma}_{1})$"


def test_a_symbol_shown_as_an_expression_is_grouped():
    f = made(name="x_r^2 + h/x_r", equation="q = h*x_r", symbols={"q": {}, "h": {}, "x_r": {"latex": "x/x_o"}})
    assert f._text_markdown(f.name) == "$(x/x_o)^{2} + h/(x/x_o)$"


# ------------------------------------------------------------- the library


def texts(formula):
    yield from (formula.name, formula.description, *formula.notes, *formula.all_instructions, *formula.assumptions,
                *formula.aliases)
    yield from (s.quantity or s.description for s in formula.symbols.values())
    yield from (figure.caption for figure in formula.figures)
    yield from (chart.caption for chart in formula._charts)
    yield from (text for row in formula.uncertainty for text in (row.why, row.note))


@pytest.mark.parametrize("formula", FORMULAS, ids=lambda f: f.qualified_id)
def test_no_math_is_left_as_plain_text(formula):
    for text in filter(None, texts(formula)):
        markdown = formula._text_markdown(text)
        rest = plain(markdown)
        # pandoc and VS Code don't take a dollar sign beside a letter or a number as math's
        assert not re.search(r"\w§|§\w", rest), (text, markdown)
        # a sign between words or numbers is a sentence's: "0 = horizontal"
        assert not re.search(r"\\_|\\\*|\^|<|>|≤|≥|'_|\w=|=\w|\bsqrt\b|\bexp\(", rest), (text, rest)
        for math in re.findall(r"\$([^$]*)\$", markdown):
            assert math.count("{") == math.count("}"), math
            assert not re.search(r"\^(\{[^{}]*\}|\w|\*)\^|'\^|\^\S*''", math), f"two powers: {math}"


def test_a_symbols_latex_has_no_bare_bar():
    """A ``|`` would end its cell in a table of symbols: ``\\rvert`` doesn't"""
    assert not [f"{f.qualified_id}: {name}" for f in FORMULAS for name, s in f.symbols.items() if "|" in (s.latex or "")]


def test_a_chart_titles_math_is_matplotlibs():
    from matplotlib.mathtext import MathTextParser

    from kilojoule.formulas import _charts

    parser = MathTextParser("path")
    titles = {_charts._title(f._text_markdown(text)) for f in FORMULAS for text in (f.name, *(c.caption for c in f._charts))}
    math = {part for title in titles for part in re.findall(r"\$[^$]*\$", title)}
    assert r"$C_{\mathrm{max}}$" in math
    for part in math:
        parser.parse(part)
    assert _charts._title(r"a\_b `c` $x \le 1$ d", width=8) == "a_b c\n$x \\le 1$\nd"
