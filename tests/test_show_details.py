"""Tests for the show letters (``#[show=SNruU]``, ``%%kilojoule --show``,
the ``display.show`` setting). A capital shows a stage with what's behind
it: ``S`` the symbolic steps of a differential equation's solution or an
integral, ``N`` unit conversions as factors. A ``u`` after ``n`` or ``r``
shows that stage's values with their uncertainty, and ``U`` how the
result's uncertainty comes from the uncertainties of the values on its
line."""

import pytest

import kilojoule as kj
from kilojoule import display, params
from kilojoule._params import ParameterError
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule._markers import canonical_show, parse_marker, parse_show
from kilojoule.units import Quantity


pytestmark = pytest.mark.usefixtures("every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _namespace(**more):
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown}
    namespace.update(more)
    return namespace


def _run(source, namespace=None, **kwargs):
    return Calculations(namespace=_namespace() if namespace is None else namespace, input_string=source,
                        **kwargs).cell_output


def _last(output) -> list:
    """The rows of the last math block in `output`"""
    block = output[output.rindex("\\begin{align}") + len("\\begin{align}"):output.rindex("\\end{align}")]
    return [row.strip() for row in block.split("\\\\\n")]


# ---------------------------------------------------------------- the letters


def test_the_letters_say_the_stages_what_is_in_detail_and_where_the_uncertainty_is():
    assert parse_show("snr") == ("snr", "", ())
    assert parse_show("SNr") == ("snr", "sn", ())
    assert parse_show("SNru") == ("snr", "sn", ("result",))
    assert parse_show("snur") == ("snr", "", ("terms",))
    assert parse_show("sNuruU") == ("snr", "nu", ("terms", "result"))
    assert parse_show("rU") == ("r", "u", ())
    assert parse_show("ruS") == ("sr", "s", ("result",))
    assert canonical_show("UruNS") == "SNruU"


@pytest.mark.parametrize("letters, why", [
    ("su", "a u follows the stage"), ("usnr", "a u follows the stage"), ("snruu", "a u follows the stage"),
    ("snR", "write ru for the result"), ("snrx", "show letters are"), ("ss", "show letters are"),
    ("U", "show letters are"), ("snrUU", "show letters are"), ("", "show letters are"),
])
def test_letters_that_cant_be_read_say_why(letters, why):
    with pytest.raises(ValueError, match=why):
        parse_show(letters)


def test_a_marker_keeps_what_its_letters_say():
    marker = parse_marker("[show=SnruU]")
    assert (marker.show, marker.details, marker.uncertainty) == ("snr", "su", ("result",))
    marker = parse_marker("[show=sr]")
    assert (marker.show, marker.details, marker.uncertainty) == ("sr", "", ())
    marker = parse_marker("[box]")
    assert (marker.details, marker.uncertainty) == (None, None)
    assert parse_marker("[show=snR]") is None


def test_the_setting_keeps_its_capitals_in_stage_order():
    assert params["display.show"] == "SNru" and params["display.uncertainty"] == "result"
    assert (display.default_stages(), display.default_details()) == ("snr", "sn")
    assert display.default_uncertainty() == ("result",)
    params["display.show"] = "rS"
    assert params["display.show"] == "Sr"
    assert (display.default_stages(), display.default_details()) == ("sr", "s")
    params["display.show"] = "UrunS"
    assert params["display.show"] == "SnruU"
    assert (display.default_details(), display.default_uncertainty()) == ("su", ("result",))
    assert display.default_stages(progression=False) == "sr"
    with pytest.raises(ParameterError, match="show letters are"):
        params["display.show"] = "sx"
    with pytest.raises(ParameterError, match="write ru for the result"):
        params["display.show"] = "snR"


def test_the_setting_gives_the_stages_a_calculation_shows():
    source = "a = Quantity(2, 'm')\nb = a*3\n"
    assert "2\\ \\mathrm{m}  \\cdot  3" in _run(source)
    params["display.show"] = "Sr"
    assert "2\\ \\mathrm{m}  \\cdot  3" not in _run(source)


def test_a_cells_letters_come_before_the_settings_and_a_lines_before_the_cells():
    source = "a = Quantity(2, 'm')\nb = a*3\nc = a*4  #[show=snr]\n"
    output = _run(source, show="sr")
    assert "2\\ \\mathrm{m}  \\cdot  3" not in output
    assert "2\\ \\mathrm{m}  \\cdot  4" in output
    with pytest.raises(TypeError, match="show letters are"):
        _run(source, show="xyz")


def test_the_magic_has_the_flag():
    from IPython.core.magic_arguments import parse_argstring

    from kilojoule.magics import KilojouleMagics

    args = parse_argstring(KilojouleMagics.kilojoule, "--show snruU")
    assert args.show == "snruU"
    assert parse_argstring(KilojouleMagics.kilojoule, "").show is None


# ---------------------------------------------------------------- S: symbolic steps

MUG = '''m = Quantity(0.35, "kg", exact=True)
c_p = Quantity(4.18, "kJ/kg/K", exact=True)
UA = Quantity(1.2, "W/K", exact=True)
T_inf = Quantity(20, "degC")
T_0 = Quantity(85, "degC")
t_0 = Quantity(0, "min")
t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == T_0
'''


def _report(output) -> str:
    return output[output.rindex("**Solved**"):]


def test_a_differential_equations_steps_are_shown_by_default():
    namespace = _namespace()
    report = _report(_run(MUG, namespace, solve=True))
    assert "general solution" in report and "separating the variables" in report
    assert namespace["T"].form is not None


def test_a_lowercase_s_on_the_equations_line_leaves_the_steps_out():
    namespace = _namespace()
    source = MUG.replace("-UA*(T - T_inf)\n", "-UA*(T - T_inf)  #[show=s]\n")
    report = _report(_run(source, namespace, solve=True))
    assert "general solution" not in report
    assert "e^{- 0.049214 t}" in report
    # worked out all the same: a later integral of T can be written in symbols
    assert namespace["T"].form is not None


def test_the_setting_leaves_the_steps_out_and_a_lines_capital_brings_them_back():
    params["display.show"] = "snr"
    namespace = _namespace()
    report = _report(_run(MUG, namespace, solve=True))
    assert "general solution" not in report
    assert namespace["T"].form is None
    unknowns.reset()
    source = MUG.replace("T(t_0) == T_0\n", "T(t_0) == T_0  #[show=S]\n")
    assert "general solution" in _report(_run(source, _namespace(), solve=True))


def test_a_cells_letters_decide_for_its_report():
    assert "general solution" not in _report(_run(MUG, _namespace(), solve=True, show="snr"))
    unknowns.reset()
    params["display.show"] = "snr"
    assert "general solution" in _report(_run(MUG, _namespace(), solve=True, show="Snr"))


INTEGRAL = '''t = kj.Variable("min")
q_0 = Quantity(50, "W")
tau = Quantity(10, "min")
t_1 = Quantity(30, "min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, 0*t_1, t_1))
'''


def test_an_integrals_steps_follow_the_letters():
    bracket = r"\right]_{"
    assert bracket in _run(INTEGRAL)
    assert bracket not in _run(INTEGRAL.replace("t_1))\n", "t_1))  #[show=snr]\n"))
    assert bracket not in _run(INTEGRAL, show="snr")
    params["display.show"] = "snr"
    assert bracket not in _run(INTEGRAL)
    assert bracket in _run(INTEGRAL.replace("t_1))\n", "t_1))  #[show=Sr]\n"))


# ---------------------------------------------------------------- N: conversions as factors

LENGTHS = "a = Quantity(2, 'm')\nb = Quantity(30, 'cm')\nc = (a + b).to('cm')\n"
FACTOR = r"\left( \frac{ 100\ \mathrm{cm} }{ 1\ \mathrm{m} } \right)"


def test_a_capital_n_shows_conversions_as_factors_and_a_lowercase_one_doesnt():
    assert FACTOR in _run(LENGTHS)  # the setting is SNr
    assert FACTOR not in _run(LENGTHS.replace(".to('cm')\n", ".to('cm')  #[show=snr]\n"))
    assert FACTOR not in _run(LENGTHS, show="snr")
    assert FACTOR in _run(LENGTHS.replace(".to('cm')\n", ".to('cm')  #[show=sNr]\n"), show="snr")
    params["display.show"] = "Snr"
    assert FACTOR not in _run(LENGTHS)
    assert FACTOR in _run(LENGTHS, show="sNr")


def test_a_lines_factors_marker_comes_before_the_letters():
    assert FACTOR not in _run(LENGTHS.replace(".to('cm')\n", ".to('cm')  #[show=sNr factors=off]\n"))
    assert FACTOR in _run(LENGTHS.replace(".to('cm')\n", ".to('cm')  #[show=snr factors=on]\n"))


def test_an_equation_lines_letters_decide_for_its_conversions_too():
    source = "a = Quantity(2, 'm')\nb = Quantity(230, 'cm')\nb == (a + Quantity(30, 'cm')).to('cm')"
    assert FACTOR in _run(source + "  #[show=sNr]\n")
    assert FACTOR not in _run(source + "  #[show=snr]\n")


# ---------------------------------------------------------------- u and U: the uncertainty

FLUX = '''k = Quantity(0.72, "W/m/K")
L = Quantity(0.250, "m")
T_1 = Quantity(22.5, "degC")
T_2 = Quantity(4.0, "degC")
q = k*(T_1 - T_2)/L  #[show=snrU]
'''


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
@pytest.mark.usefixtures("plain_digits")
def test_a_u_puts_the_uncertainty_on_its_stage_for_a_line_a_cell_or_the_notebook():
    plain = FLUX.replace("  #[show=snrU]", "")
    result = r"\left(53.28\,{\color{gray}{{\scriptstyle \pm\,0.87}}}\right)"
    term = r"\left(22.5\,{\color{gray}{{\scriptstyle \pm\,0.1}}}\right)\ \mathrm{{}^{\circ}C} -"
    assert r"\pm" not in _run(plain)
    output = _run(plain.replace("/L\n", "/L  #[show=snru]\n"))
    assert result in output and term not in output
    output = _run(plain.replace("/L\n", "/L  #[show=snur]\n"))
    assert result not in output and term in output
    # a cell's letters, for every line of it
    output = _run(plain, show="SNuru")
    assert result in output and term in output
    assert r"k &=  \left(0.72\,{\color{gray}{{\scriptstyle \pm\,0.01}}}\right)" in output
    # the setting's, and a line's own letters with no u leave it out
    params["display.show"] = "SNru"
    assert result in _run(plain)
    assert r"\pm" not in _last(_run(plain.replace("/L\n", "/L  #[show=snr]\n")))[-1]
    assert str(Quantity(2.50, "m")) == "(2.50 ± 0.01) m"


@pytest.mark.usefixtures("whole_last_digit")
def test_a_capital_u_writes_out_how_the_uncertainty_is_calculated():
    rows = _last(_run(FLUX))
    start = next(i for i, row in enumerate(rows) if row.startswith("u_{q} &="))
    formula = rows[start:]
    # the partial derivatives named, three terms to a line
    assert formula[0] == (r"u_{q} &= \Big[ \left( \frac{\partial q}{\partial k}\, u_{k} \right)^{2} + "
                          r"\left( \frac{\partial q}{\partial T_{1}}\, u_{T_{1}} \right)^{2} + "
                          r"\left( \frac{\partial q}{\partial T_{2}}\, u_{T_{2}} \right)^{2}")
    assert formula[1] == r"&\qquad + \left( \frac{\partial q}{\partial L}\, u_{L} \right)^{2} \Big]^{1/2}"
    # written out, each sum as the line has it
    assert formula[2] == (r"&= \Big[ \left( \frac{T_{1} - T_{2}}{L} \cdot u_{k} \right)^{2} + "
                          r"\left( \frac{k}{L} \cdot u_{T_{1}} \right)^{2} + "
                          r"\left( - \frac{k}{L} \cdot u_{T_{2}} \right)^{2}")
    assert formula[3] == (r"&\qquad + \left( - \frac{k \cdot \left(T_{1} - T_{2}\right)}{L^{2}} \cdot u_{L} "
                          r"\right)^{2} \Big]^{1/2}")
    # each sensitivity and uncertainty, with units
    assert formula[4].startswith(r"&= \Big[ \left( 74\ \frac{\mathrm{K}}{\mathrm{m}} \cdot 0.01\ \frac{\mathrm{W}}")
    assert r"\left( -213\ \frac{\mathrm{W}}{\mathrm{m}^{3}} \cdot 0.001\ \mathrm{m} \right)^{2} \Big]^{1/2}" in formula[5]
    assert formula[6] == r"&= 0.87\ \frac{\mathrm{W}}{\mathrm{m}^{2}}"


def test_the_calculation_isnt_shown_unless_asked():
    plain = FLUX.replace("  #[show=snrU]", "")
    assert "u_{q}" not in _run(plain)
    assert "u_{q}" in _run(plain, show="snrU")
    params["display.show"] = "SnrU"
    assert "u_{q}" in _run(plain)
    assert "u_{q}" not in _run(plain.replace("/L\n", "/L  #[show=snru]\n"))
    # with the result's own uncertainty, or without
    rows = _last(_run(plain.replace("/L\n", "/L  #[show=ruU]\n")))
    assert r"\pm" in rows[0] and rows[1].startswith("u_{q} &=")


@pytest.mark.usefixtures("whole_last_digit")
def test_few_terms_are_under_a_root_sign():
    source = "a = Quantity(2.50, 'm')\nb = Quantity(30.0, 'cm')\nc = (a + b).to('cm')  #[show=srU]\n"
    rows = _last(_run(source))
    assert rows[-4:] == [
        r"u_{c} &= \sqrt{ \left( \frac{\partial c}{\partial a}\, u_{a} \right)^{2} + "
        r"\left( \frac{\partial c}{\partial b}\, u_{b} \right)^{2} }",
        r"&= \sqrt{ \left( u_{a} \right)^{2} + \left( u_{b} \right)^{2} }",
        r"&= \sqrt{ \left( 100\ \frac{\mathrm{cm}}{\mathrm{m}} \cdot 0.01\ \mathrm{m} \right)^{2} + "
        r"\left( 0.1\ \mathrm{cm} \right)^{2} }",
        r"&= 1.0\ \mathrm{cm}",
    ]


@pytest.mark.usefixtures("whole_last_digit")
def test_a_function_has_its_derivative_and_a_number_typed_on_the_line_its_own_term():
    source = "m = Quantity(7.5, '1/m')\ntheta = kj.exp(-m*Quantity(0.100, 'm'))  #[show=srU]\n"
    rows = _last(_run(source))
    assert rows[-4] == (r"u_{\theta} &= \sqrt{ \left( \frac{\partial \theta}{\partial m}\, u_{m} \right)^{2} + "
                        r"u_{\theta,\,\text{a typed value}}^{2} }")
    assert r"\left( - 0.1 \cdot e^{- 0.1 \cdot m} \cdot u_{m} \right)^{2}" in rows[-3]
    # 0.100 m is typed to the millimeter: its part is exp(-0.75)*7.5/m*0.001 m
    assert rows[-2].endswith(r"+ \left( 0.0035 \right)^{2} }")
    assert rows[-1] == "&= 0.0059"


def test_inputs_that_share_a_cause_have_their_covariance():
    source = '''water = kj.realfluid.Properties("Water")
p_w = Quantity(200, "kPa")
h_g = water.h(p=p_w, x=1)
h_f = water.h(p=p_w, x=0)
h_fg = h_g - h_f  #[show=srU]
'''
    namespace = _namespace()
    rows = _last(_run(source, namespace))
    text = " ".join(rows)
    assert r"2\, \frac{\partial h_{fg}}{\partial h_{g}}\, \frac{\partial h_{fg}}{\partial h_{f}}\, u\left( h_{g},\, h_{f} \right)" in text
    assert r"\left( u_{h_{g}} \right)^{2} + \left( -u_{h_{f}} \right)^{2} - 2 \cdot u\left( h_{g},\, h_{f} \right)" in text
    # less than the two uncertainties added in quadrature
    h_g, h_f, h_fg = (namespace[name] for name in ("h_g", "h_f", "h_fg"))
    separately = (h_g.uncertainty.magnitude**2 + h_f.uncertainty.magnitude**2)**0.5
    assert h_fg.uncertainty.magnitude < separately


def test_a_property_lookup_has_its_sources_term_and_no_derivatives_written_out():
    source = '''water = kj.realfluid.Properties("Water")
T_w = Quantity(80.0, "degC", uncertainty=1)
p_w = Quantity(200., "kPa")
mu = water.mu(T=T_w, p=p_w)  #[show=srU]
'''
    rows = _last(_run(source))
    start = next(i for i, row in enumerate(rows) if row.startswith(r"u_{\mu} &="))
    assert r"u_{\mu,\,\text{viscosity of water}}^{2} \Big]^{1/2}" in rows[start]
    # the next row is the numbers: the lookup can't be read with symbols
    assert r"\mathrm{Pa} \cdot \mathrm{s}" in rows[start + 1]
    assert rows[-1].startswith(r"&= 5.7\times 10^{-6}")


def test_an_exact_result_and_an_array_have_no_rows():
    assert "u_{b}" not in _run("a = Quantity(2, 'm')\nb = a*3  #[show=snrU]\n")
    source = "a = Quantity([1.0, 2.0], 'm')\nb = a*3  #[show=snrU]\n"
    assert "u_{b}" not in _run(source)
    # a value typed in has nothing to propagate
    assert "u_{a}" not in _run("a = Quantity(2.5, 'm')  #[show=snrU]\n")


def test_substance_units_put_no_factor_in_the_derivatives():
    source = '''water = kj.realfluid.Properties("Water")
p_w = Quantity(200, "kPa")
h_g = water.h(p=p_w, x=1)
h_f = water.h(p=p_w, x=0)
h_fg = (h_g - h_f).to("kJ/kg")  #[show=srU]
'''
    text = " ".join(_last(_run(source)))
    assert r"\left( u_{h_{g}} \right)^{2}" in text and "1000" not in text


def test_a_student_copy_keeps_a_lines_letters_as_they_were_written():
    from kilojoule.assignments._student import _options_text

    assert _options_text(parse_marker("[3 box show=SNuruU uncertainty=relative]")) == "box show=SNuruU uncertainty=relative"
    assert _options_text(parse_marker("[show=sn]")) == "show=sn"


# ---------------------------------------------------------------- the keywords


def _marked(text, **kwargs):
    """`FLUX`, its last line with marker `text`"""
    return _run(FLUX.replace("  #[show=snrU]", f"  #[{text}]" if text else ""), **kwargs)


@pytest.mark.parametrize("letters, words", [
    ("SNruU", "symbolic=steps numeric=factors result=show uncertainty=result,details"),
    ("snuru", "symbolic=line numeric=values result=show uncertainty=terms,result"),
    ("sr", "symbolic=line numeric=hide result=show uncertainty=hide"),
    ("nur", "symbolic=hide numeric=values result=show uncertainty=terms"),
    ("snrU", "symbolic=line numeric=values result=show uncertainty=details"),
])
def test_the_keywords_say_what_the_letters_do(letters, words):
    for cell in ("SNr", "snuruU"):
        assert _marked(words, show=cell) == _marked(f"show={letters}", show=cell)
    flags = dict(token.split("=") for token in words.split())
    uncertainty = flags.pop("uncertainty")
    assert _marked("", shown=flags, uncertainty=uncertainty) == _marked("", show=letters)
    params.update({f"display.{stage}": word for stage, word in {**flags, "uncertainty": uncertainty}.items()})
    assert params["display.show"] == letters
    assert _marked("") == _marked(f"show={letters}")


def test_a_keyword_changes_its_own_stage_and_leaves_the_rest():
    # (each output is of the same cell: only q's line differs)
    assert _marked("uncertainty=hide", show="SNruU") != _marked("", show="SNruU")
    assert _last(_marked("uncertainty=hide", show="SNruU")) == _last(_marked("", show="SNr"))
    assert _last(_marked("numeric=hide", show="SNru")) == _last(_marked("", show="Sru"))
    assert _last(_marked("uncertainty=result", show="sr")) == _last(_marked("", show="sru"))
    # on a line with letters too, whichever comes first
    assert _marked("show=sr uncertainty=result") == _marked("uncertainty=result show=sr") == _marked("show=sru")


@pytest.mark.usefixtures("plain_digits")
def test_the_uncertainty_keyword_takes_a_list_with_how_and_whether():
    marker = parse_marker("[uncertainty=result,details,relative,quick, box]")
    assert marker.words == {"uncertainty": ("result", "details")}
    assert (marker.uncertainty_form, marker.uncertainty_level, marker.box) == ("relative", "quick", True)
    # a comma separates options too, as in any marker
    marker = parse_marker("[uncertainty=relative,box,show=sr]")
    assert (marker.uncertainty_form, marker.box, marker.show) == ("relative", True, "sr")
    assert parse_marker("[uncertainty=off]").words == {}
    output = _marked("uncertainty=result,relative")
    assert r"53.28\ \frac{\mathrm{W}}{\mathrm{m}^{2}}\ {\color{gray}" in output and r"\,\%" in output


@pytest.mark.parametrize("text, why", [
    ("[numeric=all]", "needs hide, values or factors"), ("[result=no]", "needs hide or show"),
    ("[symbolic=line symbolic=steps]", "repeats `symbolic=`"),
    ("[uncertainty=result uncertainty=details]", "join the words with commas"),
    ("[uncertainty=result,result]", "repeat or contradict"), ("[uncertainty=on,off]", "repeat or contradict"),
])
def test_a_keyword_that_cant_be_read_says_why(text, why):
    from kilojoule._markers import marker_problem

    assert parse_marker(text) is None and why in marker_problem(text)


@pytest.mark.usefixtures("whole_last_digit", "no_plus_minus")
def test_a_line_shows_one_stage_at_least():
    assert _last(_marked("symbolic=hide numeric=hide result=hide")) == _last(_marked("show=snr"))


def test_the_settings_in_words_and_in_letters_are_one():
    params["display.show"] = "SNruU"
    assert [params[f"display.{name}"] for name in ("symbolic", "numeric", "result", "uncertainty")] == [
        "steps", "factors", "show", "result,details"]
    params["display.uncertainty"] = ["terms"]
    assert params["display.show"] == "SNur"
    params["display.show"] = "sr"  # the last one set wins
    assert (params["display.numeric"], params["display.uncertainty"]) == ("hide", "hide")
    # together, whichever is first
    params.update(display={"uncertainty": "result", "show": "snr"})
    assert params["display.show"] == "snru"
    changed = params.changed()
    del changed["display.equation_numbers"]  # the file's fixture sets it
    assert changed == {"display.show": "snru"}
    # both hidden before the third is shown again: only what they come to counts
    params["display.show"] = "s"
    params.update(display={"symbolic": "hide", "result": "show"})
    assert params["display.show"] == "r"
    with pytest.raises(ParameterError, match="can't all be 'hide'"):
        params["display.result"] = "hide"
    with pytest.raises(ParameterError, match="display.uncertainty_form"):
        params["display.uncertainty"] = "relative"
    with pytest.raises(ParameterError, match="must be 'hide'"):
        params["display.uncertainty"] = "none"
    with params.context(display={"uncertainty": "result"}):
        assert params["display.show"] == "ru"
    assert params["display.show"] == "r"


def test_setup_and_a_profile_take_the_words(tmp_path):
    (tmp_path / "kilojoule.toml").write_text(
        '[profiles.lab]\npreset = "thermo"\n[profiles.lab.display]\nuncertainty = "result,details"\n')
    try:
        kj.setup(profile="lab", config=str(tmp_path / "kilojoule.toml"), quiet=True)
        assert params["display.show"] == "SNruU"
        kj.setup(profile="lab", config=str(tmp_path / "kilojoule.toml"), display={"show": "snr"}, quiet=True)
        assert params["display.show"] == "snr"  # the notebook's comes after the profile's
    finally:
        kj.setup("thermo", quiet=True)


def test_the_magic_takes_the_words():
    from unittest import mock

    from kilojoule import magics

    with mock.patch.object(magics, "Calculations") as made:
        magics.KilojouleMagics(shell=None)._run(
            "kilojoule", "--numeric values --uncertainty result,details", "a = 1", {})
    options = made.call_args.kwargs
    assert options["shown"] == {"numeric": "values"} and options["uncertainty"] == "result,details"
    with pytest.raises(TypeError, match="shown takes symbolic, numeric, result"):
        _marked("", shown={"numeric": "all"})
    with pytest.raises(TypeError, match="takes hide, or any of"):
        _marked("", uncertainty="none")


def test_a_differential_equations_steps_by_keyword():
    for text in ("symbolic=line", "show=s"):
        unknowns.reset()
        output = _run(MUG.replace("(T - T_inf)\n", f"(T - T_inf)  #[{text}]\n"), solve=True)
        assert "general solution" not in output
    # a keyword for another stage says nothing of the steps
    unknowns.reset()
    assert "general solution" in _run(MUG.replace("(T - T_inf)\n", "(T - T_inf)  #[uncertainty=hide]\n"), solve=True)
    unknowns.reset()
    assert "general solution" not in _run(MUG, solve=True, shown={"symbolic": "line"})


def test_an_unknowns_line_keeps_its_own_stages_with_a_keyword():
    plain = "a = Quantity(2, 'm')\nb = a*c_x"
    assert _run(plain + "  #[uncertainty=result]\n") == _run(plain + "\n")
    unknowns.reset()
    assert _run(plain + "  #[numeric=values]\n") == _run(plain + "  #[show=sn]\n")


def test_an_equation_line_takes_the_keywords():
    source = "a = Quantity(2.0, 'm')\n#= b = a*3"
    assert _run(source + "  #[numeric=values uncertainty=terms]\n") == _run(source + "  #[show=snu]\n")
    assert r"\pm" in _run(source + "  #[show=snu]\n")


def test_a_student_copy_keeps_the_keywords():
    from kilojoule.assignments._student import _options_text

    text = "show=sr numeric=values uncertainty=result,details,relative,quick"
    assert _options_text(parse_marker(f"[3 {text}]")) == text
