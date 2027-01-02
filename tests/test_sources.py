# -*- coding: utf-8 -*-
"""Tests for kj.Sources(), the list of sources a notebook used
"""

import textwrap

import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule.references import _sources
from kilojoule.references import Reference


@pytest.fixture(autouse=True)
def fresh():
    _sources.clear()
    yield
    _sources.clear()


def _keys(sources=None):
    return [r.key for r in (sources or kj.Sources(software=None)).references]


def _uses(key):
    return _sources._USED[key].uses


# ------------------------------------------------------------- properties


def test_coolprop_cites_each_fluids_own_papers_by_property():
    water = kj.realfluid.Properties("water")
    water.h(T=Quantity(100, "degC"), x=0)
    water.s(T=Quantity(100, "degC"), x=1)
    assert _keys() == ["Wagner-JPCRD-2002"]
    assert _uses("Wagner-JPCRD-2002") == {"water": ["h", "s"]}
    water.mu(T=Quantity(50, "degC"), p=Quantity(1, "atm"))
    assert "Huber-JPCRD-2009" in _keys()  # viscosity: its own paper
    assert _uses("Huber-JPCRD-2009") == {"water": ["mu"]}
    assert "Huber-JPCRD-2012" not in _keys()  # conductivity wasn't used


def test_a_property_used_inside_another_is_not_recorded_again():
    hg = kj.realfluid.Properties("mercury")
    hg.Pr(T=Quantity(300, "K"))
    # Pr = mu c_p / k: each correlation once, named by what it gives
    assert _uses("Assael2012") == {"mercury": ["mu"]}
    assert _uses("McBride2002") == {"mercury": ["c_p"]}
    assert _uses("Powell1966") == {"mercury": ["k"]}


def test_building_an_object_records_nothing():
    kj.realfluid.Properties("water")
    kj.idealgas.Properties("Air")
    kj.humidair.Properties()
    assert _keys() == []
    assert _sources._SOFTWARE == {}
    assert kj.Sources().software[0][0] == "kiloJoule"  # always listed


def test_coolprop_without_a_transport_model_cites_nasas_fit():
    co = kj.realfluid.Properties("CarbonMonoxide")
    co.mu(T=Quantity(400, "K"), p=Quantity(1, "atm"))
    assert _uses("Svehla1995") == {"carbon monoxide": ["mu"]}


def test_ideal_gases_cite_nasa_glenn_and_below_its_fits_coolprops_equation():
    kj.idealgas.Properties("Air").h(T=Quantity(300, "K"))
    assert _uses("McBride2002") == {"air": ["h"]}
    propane = kj.idealgas.Properties("propane")
    propane.cp(T=Quantity(400, "K"))
    assert _uses("McBride2002") == {"air": ["h"], "propane": ["c_p"]}
    assert "CoolProp" not in {s.name for s in kj.Sources().software}
    # below 298.15 K: the paper of CoolProp's equation of state for it
    propane.h(T=Quantity(250, "K"))
    assert _uses("McBride2002") == {"air": ["h"], "propane": ["c_p"]}
    equation, = propane.references[1:]
    assert _uses(equation.key) == {"propane": ["h"]}
    assert {s.name: s.used for s in kj.Sources().software}["CoolProp"] == ["propane"]


def test_solids_and_humid_air():
    kj.solid.Properties("copper").alpha(T=Quantity(300, "K"))
    assert _uses("Swanson1953") == {"copper": ["rho"]}
    paint = kj.solid.Surface("Z-93")
    paint.emissivity(Quantity(300, "K"))
    paint.alpha_s()
    assert _uses("Henninger1984") == {"white paint, Z-93": ["emissivity", "solar_absorptivity"]}
    ha = kj.humidair.Properties()
    ha.h(T=Quantity(25, "degC"), rel_hum=0.5)
    assert _uses("Herrmann-2009") == {"humid air": ["h"]}
    assert {s.name: s.used for s in kj.Sources().software}["CoolProp"] == ["humid air"]


def test_humid_air_transport_cites_the_mixing_rule_and_both_fluids():
    ha = kj.humidair.Properties()
    state = dict(T=Quantity(25, "degC"), rel_hum=0.5)
    ha.mu(**state)
    ha.k(**state)
    ha.nu(**state)
    assert _uses("Tsilingiris2008") == {"humid air": ["mu", "k", "nu"]}
    assert _uses("Wilke1950") == {"humid air": ["mu", "k", "nu"]}
    assert _uses("Lemmon-IJT-2004") == {"humid air": ["mu", "k", "nu"]}
    assert _uses("Huber-JPCRD-2009") == {"humid air": ["mu", "nu"]}
    assert _uses("Huber-JPCRD-2012") == {"humid air": ["k"]}
    assert _uses("Herrmann-2009") == {"humid air": ["nu"]}  # the density


def test_setup_clears_the_record():
    kj.realfluid.Properties("water").h(T=Quantity(100, "degC"), x=0)
    assert _keys()
    kj.setup("thermo", quiet=True)
    assert _keys() == []


def test_a_failed_lookup_records_nothing():
    water = kj.realfluid.Properties("water")
    with pytest.raises(Exception):
        water.h(T=Quantity(100, "degC"))  # one property doesn't fix the state
    assert _keys() == []


def test_realfluid_references_include_the_fluids_papers():
    keys = [r.key for r in kj.realfluid.Properties("water").references]
    assert keys == ["Bell2014", "Wagner-JPCRD-2002", "Huber-JPCRD-2009", "Huber-JPCRD-2012", "Mulero-JPCRD-2012"]
    assert "equation of state: Wagner and Pruß (2002)" in kj.realfluid.Properties("water").source


# ---------------------------------------------------------------- formulas


def test_a_formula_called_cites_its_sources():
    kj.formulas.dittus_boelter(Re_D=1e4, Pr=0.7, process="heating")
    # its own, and the text its accuracy was read from
    assert set(_keys()) == {"Dittus1930", "Winterton1998", "LienhardLienhard2024"}
    assert _sources._USED["Dittus1930"].kind == _sources.FORMULA
    assert list(_uses("Dittus1930")) == [kj.formulas.dittus_boelter.name]


@pytest.fixture
def notebook():
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    yield namespace
    unknowns.reset()


def _cell(source, namespace):
    from kilojoule.display import Calculations

    return Calculations(namespace=namespace, input_string=textwrap.dedent(source)).cell_output


def test_formulas_in_showcalc_are_cited(notebook):
    _cell("Nu = kj.formulas.hilpert(Re_D=2e4, Pr=0.7)\n", notebook)
    assert "Hilpert1933" in _keys()
    _cell("#= formulas.dittus_boelter\n", notebook)  # shown in the solution: cited too
    assert "Dittus1930" in _keys()


def test_looking_up_a_formula_cites_nothing():
    kj.formulas.search("Nusselt")
    kj.formulas.hilpert._repr_markdown_()
    assert _keys() == []


# ---------------------------------------------------------------- the list


def test_the_list_has_sections_sorted_by_author():
    kj.realfluid.Properties("mercury").Pr(T=Quantity(300, "K"))
    kj.formulas.hilpert(Re_D=2e4, Pr=0.7)
    sources = kj.Sources()
    assert list(sources.sections) == ["Equations and correlations", "Properties"]
    assert [u.reference.key for u in sources.sections["Properties"]] == [
        "Assael2012", "McBride2002", "Powell1966"]
    text = sources.markdown()
    assert text.startswith("### Sources\n")
    assert text.index("**Equations and correlations**") < text.index("**Properties**") \
        < text.index("**Software**")
    assert "*Used for: mercury (mu).*" in text
    assert "<https://doi.org/10.1063/1.4729873>" in text
    assert sources._repr_markdown_() == text
    assert "Used for: mercury (mu)." in str(sources)


def test_it_is_a_snapshot():
    sources = kj.Sources()
    kj.formulas.hilpert(Re_D=2e4, Pr=0.7)
    assert "Hilpert1933" not in [r.key for r in sources]
    assert "Hilpert1933" in [r.key for r in kj.Sources()]


def test_software_choices():
    kj.realfluid.Properties("water").h(T=Quantity(100, "degC"), x=0)
    names = [s[0] for s in kj.Sources().software]
    assert names[:2] == ["kiloJoule", "CoolProp"]
    assert [s[0] for s in kj.Sources(software="data").software] == ["kiloJoule", "CoolProp"]
    everything = [s[0] for s in kj.Sources(software="all").software]
    assert everything[:2] == ["kiloJoule", "CoolProp"] and "NumPy" in everything \
        and "Pint" in everything
    assert kj.Sources(software=None).software == []
    with pytest.raises(ValueError, match="software is"):
        kj.Sources(software="most")
    assert kj.Sources().software[0][1] == kj.__version__


def test_bibtex():
    kj.realfluid.Properties("water").h(T=Quantity(100, "degC"), x=0)
    text = kj.Sources(software="all").bibtex()
    assert "@article{Wagner-JPCRD-2002," in text and "@article{Bell2014," in text
    assert "author = {C. R. Harris and K. J. Millman and S. J. van der Walt and others}" in text


def test_an_empty_list():
    assert "No sources used" in kj.Sources(software=None).markdown()


def test_markdown_is_escaped():
    ref = Reference(key="X2000", authors=("A. *Star*",), year=2000, title="Under_score <b>",
                    publication="J. [Brackets]", volume="1")
    text = _sources._markdown_reference(ref)
    assert r"\*Star\*" in text and r"Under\_score \<b\>" in text and r"*J. \[Brackets\]* 1" in text


# ---------------------------------------------------------------- BibTeX


def test_bibtex_parser_and_latex():
    text = r"""
    @Comment{ignored}
    @Article{A-2001,
      Author = {M{\"u}ller, J. and Pru\ss, A. and M.J Assael and others},
      Title = {{Heat} in {CO$_2$} -- a {\it test}},
      Journal = {J. Test}, Year = 2001, Volume = {3}, Pages = {1--9},
      Doi = {https://doi.org/10.1/x}
    }
    """
    [(key, kind, fields)] = list(_sources.parse_bibtex(textwrap.dedent(text)))
    assert (key, kind, fields["year"]) == ("A-2001", "article", "2001")
    ref = _sources._bibtex_reference(key, kind, fields)
    assert ref.authors == ("J. Müller", "A. Pruß", "M. J. Assael", "et al.")
    assert ref.title == "Heat in CO$_2$ – a test"
    assert (ref.pages, ref.doi) == ("1-9", "10.1/x")
    assert ref.short == "Müller et al. (2001)"


def test_coolprops_library_parses_cleanly():
    library = _sources._coolprop_library()
    assert len(library) > 300
    for ref in library.values():
        assert "\\" not in ref.title + "".join(ref.authors) and "{" not in ref.title
    assert _sources.coolprop_reference("Water", "EOS").key == "Wagner-JPCRD-2002"
    assert _sources.coolprop_reference("not a fluid", "EOS") is None


def test_recording_never_breaks_a_calculation(monkeypatch):
    def broken(*args):
        raise RuntimeError("no")

    monkeypatch.setattr(_sources, "coolprop_reference", broken)
    water = kj.realfluid.Properties("water")
    assert water.h(T=Quantity(100, "degC"), x=0).magnitude > 0


# ------------------------------------------------- the states table


@pytest.fixture
def table():
    """Two water states fixed by states.fix(), in a fresh notebook"""
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *\n"
         "kj.setup('thermo', quiet=True)\n"
         "water = kj.realfluid.Properties('water')\n"
         "T[1] = qty('100 degC'); x[1] = 0; kj.states.fix(1, water, T, x)\n"
         "T[2] = qty('200 degC'); p[2] = qty('100 kPa'); kj.states.fix(2, water, T, p)\n",
         namespace)
    yield namespace
    kj.setup("thermo", quiet=True)


def _wagner():
    sources = kj.Sources()
    [use] = [u for u in sources.sections["Properties"] if u.reference.key == "Wagner-JPCRD-2002"]
    return use


def test_fix_values_are_table_only_until_read(table):
    use = _wagner()
    assert use.uses == {}
    assert set(use.table["water"]) >= {"h", "s", "v", "u", "p"}
    assert "M" not in use.table["water"]  # fix() asks for M, doesn't store it
    exec("q_in = h[2] - h[1]", table)
    use = _wagner()
    assert use.uses == {"water": ["h"]}
    assert "h" not in use.table["water"]  # used for one state: not "only" in the table
    [coolprop] = [s for s in kj.Sources().software if s.name == "CoolProp"]
    assert coolprop.used == ["water"] and coolprop.table_only == []


def test_displays_dont_count(table):
    exec("kj.Summary(); kj.Summary(s[1:2]); repr(kj.states); kj.states.display(show=False)",
         table)
    assert _wagner().uses == {}


def test_other_reads_by_the_notebook(table):
    exec("total = sum(v[1:2])", table)
    assert _wagner().uses == {"water": ["v"]}
    exec("u_2 = kj.states[2, 'u']", table)
    exec("dS = Delta_s[1, 2]", table)
    assert _wagner().uses == {"water": ["v", "u", "s"]}


def test_showcalc_reads_count(table):
    from kilojoule.display import Calculations

    Calculations(namespace=table, input_string="dh = h[2] - u[2]\n")
    assert _wagner().uses == {"water": ["h", "u"]}  # p[2] was given: no source


def test_a_diagram_uses_its_axes(table):
    import matplotlib

    matplotlib.use("Agg")
    exec("Ts = water.Ts_diagram(); Ts.plot_state(kj.states[2])", table)
    assert {"s"} <= set(_wagner().uses["water"])


def test_an_overwritten_value_drops_out(table):
    exec("v[1] = qty('1 m^3/kg')", table)  # the notebook's own value now
    assert "v" in _wagner().table["water"]  # still state 2's
    exec("v[2] = qty('2 m^3/kg')", table)
    assert "v" not in _wagner().table["water"]


def test_table_only_is_shown_on_its_own_line(table):
    exec("q_in = h[2] - h[1]", table)
    text = kj.Sources().markdown()
    assert "\\\n  *Used for: water (h).*\\\n  *States table only: water (" in text
    assert "    States table only: water (" in str(kj.Sources())


def test_from_notebook():
    assert _sources.from_notebook(1)  # this test file is the notebook's code
    code = compile("_sources.from_notebook(1)", "<kilojoule>", "eval")
    assert eval(code, {"_sources": _sources})


def test_in_a_kilojoule_cell_the_list_is_formatted_as_in_a_cell_of_its_own():
    from kilojoule.display import Calculations

    kj.realfluid.Properties("water").h(T=Quantity(100, "degC"), x=0)
    shown = []

    class Report(Calculations):
        def _add_markdown(self, markdown):
            shown.append(markdown)

    Report(namespace={"kj": kj}, input_string="kj.Sources(software=None)\n")
    assert "**Properties**" in "".join(shown) and "\n- " in "".join(shown)
