"""The theory pages of a formula set's docs: a topic's introduction, and the
concepts the formulas share, each a page that every formula using it links to"""

import re
import sys
import textwrap
from pathlib import Path

import pytest

from kilojoule.formulas import _docs, _theory
from kilojoule.formulas._sets import collect, link
from kilojoule.formulas._sphinx import builtin_sets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

FORMULA = """\
    schema = 1
    name = "Cylinder in a stream"
    kind = "correlation"
    description = "Average Nusselt number of a cylinder, from its Reynolds number"
    equation = "Nu_D = 0.3*Re_D**0.5"
    output = "Nu_D"
    note = "A laminar boundary layer covers the front of the cylinder; the boundary layer separates behind it."

    [applies_to]
    regime = "laminar"

    [symbols]
    Nu_D = { quantity = "average Nusselt number" }
    Re_D = { quantity = "Reynolds number" }
"""

DEFINITION = """\
    schema = 1
    name = "Reynolds number"
    kind = "definition"
    equation = "Re_D = V*D/nu"
    output = "Re_D"

    [symbols]
    Re_D = { quantity = "Reynolds number" }
    V = { quantity = "speed", units = "m/s" }
    D = { quantity = "diameter", units = "m" }
    nu = { quantity = "kinematic viscosity", units = "m^2/s" }
"""

SET = """\
    schema = 1
    title = "Flow"
    description = "Flow past bodies."

    [applies_to]
    regime = ["laminar", "turbulent"]

    [[pages]]
    name = "cylinders"
    title = "Cylinders"
    description = "Cylinders in a stream."
    ids = ["cylinder", "reynolds_number"]
"""

REYNOLDS = """\
    ---
    title: Reynolds number
    summary: The ratio of inertia to viscous forces in a flow.
    group: Groups
    symbol: Re
    formulas: [flow.reynolds_number]
    builds_on: [boundary-layer]
    ---

    # Reynolds number

    ## What it compares

    Inertia against viscosity, inside a [boundary layer](boundary-layer.md).

    ## In use

    The [cylinder's correlation](../flow/cylinder.toml) takes it, as the [introduction](../flow/theory/cylinders.md) says.
"""

LAYER = """\
    ---
    title: Boundary layer
    summary: The thin layer of fluid against a surface.
    group: Flow
    terms: [boundary layer]
    applies_to: [regime=laminar, kind=correlation]
    ---

    ## What it is

    A thin layer. The Reynolds number says how thin.

    ![A layer](figures/layer.svg)

    ## How it grows

    Downstream.
"""

INTRO = """\
    ---
    title: Cylinders
    summary: Flow across a cylinder.
    builds_on: [boundary-layer, reynolds-number]
    ---

    # Cylinders

    ## The physics

    A boundary layer forms on the front. See the [Reynolds number](../../concepts/reynolds-number.md) and the
    [correlation](../cylinder.toml).

    ## Example: a pipe

    ```python
    print("a boundary layer, in code")
    ```

    ## Where to go from here

    The [subject](index.md).
"""


def _write(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


@pytest.fixture
def library(tmp_path):
    """A folder of sets with one set, its theory pages and two concepts: the sets read from it"""
    root = tmp_path / "formulas"
    _write(root / "flow", "set.toml", SET)
    _write(root / "flow", "cylinder.toml", FORMULA)
    _write(root / "flow", "reynolds_number.toml", DEFINITION)
    _write(root / "flow" / "theory", "cylinders.md", INTRO)
    _write(root / "flow" / "theory", "index.md", "---\nsummary: Everything that flows.\n---\n\nFlow past bodies, a topic at a time.\n")
    _write(root / "concepts", "reynolds-number.md", REYNOLDS)
    _write(root / "concepts", "boundary-layer.md", LAYER)
    _write(root / "concepts", "index.md", "---\ntitle: Ideas\ngroups: [Flow, Groups]\n---\n\nThe ideas.\n")
    _write(root / "concepts" / "figures", "layer.svg", "<svg xmlns='http://www.w3.org/2000/svg'/>")

    def read():
        sets, problems, extends = collect([("checked", root, None)])
        problems += link(sets, extends, lambda name, given: None)
        assert problems == []
        return list(sets.values())

    return root, read


# ------------------------------------------------------------- the files


def test_front_matter_is_read_with_no_yaml_library():
    fields, body = _theory.front_matter(textwrap.dedent("""\
        ---
        title: "Fick's law: diffusion"
        terms: [Fick's law, "one, with a comma", plain]
        builds_on:
          - first
          - second
        empty:
        ---
        The text.
        """))
    assert fields == {"title": "Fick's law: diffusion", "terms": ["Fick's law", "one, with a comma", "plain"],
                      "builds_on": ["first", "second"], "empty": []}
    assert body.strip() == "The text."
    assert _theory.front_matter("No front matter.") == ({}, "No front matter.")


def test_front_matter_that_cant_be_read_says_where():
    with pytest.raises(_theory.TheoryError, match="no closing ---"):
        _theory.front_matter("---\ntitle: x\n", "page.md")
    with pytest.raises(_theory.TheoryError, match="line 3"):
        _theory.front_matter("---\ntitle: x\nnot a pair\n---\n", "page.md")


def test_concepts_are_read_from_their_folder(library):
    root, _ = library
    concepts, problems = _theory.read_concepts(root / "concepts")
    assert problems == [] and [c.name for c in concepts] == ["boundary-layer", "reynolds-number"]
    layer = concepts.get("boundary-layer")
    assert layer.terms == ("boundary layer",) and layer.applies_to == (("regime", "laminar"), ("kind", "correlation"))
    reynolds = concepts.get("reynolds-number")
    assert reynolds.terms == ("Reynolds number",)  # its title, when it names none
    assert reynolds.body.startswith("## What it compares")  # the title again, as a heading, isn't part of its text
    assert [group for group, _ in concepts.grouped()] == ["Flow", "Groups"]
    assert concepts.leads_to(layer) == [reynolds]


def test_a_concept_without_a_summary_is_a_problem(tmp_path):
    _write(tmp_path, "bare.md", "---\ntitle: Bare\n---\n")
    _write(tmp_path, "more.md", "---\ntitle: More\nsummary: It is.\nwidth: 3\n---\n")
    concepts, problems = _theory.read_concepts(tmp_path)
    assert len(concepts) == 0
    assert "its title and its summary" in problems[0][1] and "width" in problems[1][1]


# ------------------------------------------------------------- links to concepts


def _linker():
    concepts = [_theory.Concept("boundary-layer", title="Boundary layer", summary='The "thin" layer.',
                                terms=("boundary layer", "thermal boundary layer"), applies_to=(("regime", "laminar"),)),
                _theory.Concept("ideal-gas", title="Ideal gas", summary="A gas.", terms=("ideal gas",))]
    return _theory.Linker(concepts, lambda concept: f"c/{concept.name}.md")


def test_a_term_is_linked_where_its_named_once():
    linker = _linker()
    seen, used = set(), []
    text = linker.link("A boundary layer grows. The boundary layer thickens.", seen, used=used)
    assert text == ('A [boundary layer](c/boundary-layer.md "The \'thin\' layer.") grows. The boundary layer thickens.')
    assert seen == {"boundary-layer"} and [c.name for c in used] == ["boundary-layer"]
    assert linker.link("The boundary layer.", seen) == "The boundary layer."  # linked already
    assert "](c/" in linker.link("The boundary layer.", seen, every=True)


def test_the_longest_term_a_plural_and_a_hyphen_are_matched():
    linker = _linker()
    assert linker.link("thermal boundary layers") == (
        '[thermal boundary layers](c/boundary-layer.md "The \'thin\' layer.")')
    assert "[boundary-layer](c/boundary-layer.md" in linker.link("a boundary-layer thickness")
    assert "[Ideal gases](c/ideal-gas.md" in linker.link("Ideal gases expand.")
    assert linker.link("an unboundary layering") == "an unboundary layering"  # whole words only


def test_a_persons_law_is_not_the_law_of_that_name():
    law = _theory.Concept("second-law", title="The second law of thermodynamics", summary="What gives a process its direction",
                          terms=("second law", "Newton's law of viscosity"))
    linker = _theory.Linker([law], lambda concept: "second-law.md")
    assert "](" not in linker.link("It follows from Newton's second law.")
    assert "[second law](second-law.md" in linker.link("It breaks the second law.")
    assert "[Newton's law of viscosity](" in linker.link("It follows Newton's law of viscosity.")


def test_math_code_and_links_are_left_as_they_are():
    linker = _linker()
    for text in ("$\\delta$ is the `boundary layer` thickness", "see [the boundary layer](x.md) here",
                 "$$\nboundary layer\n$$", '<a id="boundary layer"></a>'):
        assert linker.link(text) == text


def test_an_applies_to_value_links_its_concept():
    linker = _linker()
    assert linker.value("regime", "laminar").startswith("[laminar](c/boundary-layer.md")
    assert linker.value("regime", "turbulent") == "turbulent"
    one_set = _theory.Linker([_theory.Concept("m", title="M", summary="M.", applies_to=(("heat.mode", "convection"),))],
                             lambda concept: "m.md")
    assert one_set.value("mode", "convection", set_name="heat").startswith("[convection](m.md")
    assert one_set.value("mode", "convection", set_name="mass") == "convection"


# ------------------------------------------------------------- the pages


def test_the_pages_link_each_other(library, tmp_path):
    root, read = library
    out = tmp_path / "out"
    _docs.write(out, read(), title="Formulas and theory")
    topic = (out / "flow-cylinders.md").read_text(encoding="utf-8")
    # the path down to the page, its lead, and what it builds on
    assert "[Formulas and theory](index.md) › [Flow](flow.md) › Cylinders" in topic
    assert "Flow across a cylinder." in topic
    assert "**Builds on:** [Boundary layer](concepts/boundary-layer.md" in topic
    # the introduction's links lead to the pages the files become
    assert "[Reynolds number](concepts/reynolds-number.md)" in topic
    assert "[correlation](#formula-flow-cylinder)" in topic and "[subject](flow.md)" in topic
    # a concept is linked where the text first names it, and not in the code
    assert 'A [boundary layer](concepts/boundary-layer.md "The thin layer of fluid against a surface.") forms' in topic
    assert 'print("a boundary layer, in code")' in topic
    # the formula's section: where it is, its concepts linked in its texts, its symbols and what it applies to
    section = topic[topic.index('<a id="formula-flow-cylinder"></a>'):]
    assert "### Cylinder in a stream" in section
    assert "[Flow](flow.md) › [Cylinders](flow-cylinders.md)" in section
    assert "· [correlation](concepts/boundary-layer.md" in section  # its kind, in the line under its name
    assert "regime = [laminar](concepts/boundary-layer.md" in section
    assert "average [Nusselt number]" not in section  # no such concept
    assert "| [Reynolds number](concepts/reynolds-number.md" in section
    assert section.count("[boundary layer](concepts/boundary-layer.md") == 1  # once in its texts
    assert "**Concepts:** [Reynolds number](concepts/reynolds-number.md" in section
    # the set's page: its overview and its topics
    subject = (out / "flow.md").read_text(encoding="utf-8")
    assert "Everything that flows." in subject and "Flow past bodies, a topic at a time." in subject
    assert "- [Cylinders](flow-cylinders.md)" in subject and "*2 formulas*" in subject
    # the first page: the sets and the concepts
    home = (out / "index.md").read_text(encoding="utf-8")
    assert "- [Flow](flow.md)" in home and "[2 concepts](concepts/index.md)" in home


def test_a_concepts_page_says_what_defines_it_and_what_uses_it(library, tmp_path):
    root, read = library
    out = tmp_path / "out"
    _docs.write(out, read(), title="Formulas and theory")
    page = (out / "concepts" / "reynolds-number.md").read_text(encoding="utf-8")
    assert "[Formulas and theory](../index.md) › [Ideas](index.md) › [Groups](index.md#groups) › Reynolds number" in page
    assert "**Builds on:** [Boundary layer](boundary-layer.md" in page
    assert "[boundary layer](boundary-layer.md)" in page  # the link its text has
    assert "[cylinder's correlation](../flow-cylinders.md#formula-flow-cylinder)" in page
    assert "[introduction](../flow-cylinders.md)" in page
    assert "## Its formulas" in page and "| [Reynolds number](../flow-cylinders.md#formula-flow-reynolds-number) |" in page
    assert "## Formulas that use it\n\n1 formula, on this page:" in page
    assert "**[Flow: Cylinders](../flow-cylinders.md)** (1): [Cylinder in a stream](../flow-cylinders.md#formula-flow-cylinder)" in page
    layer = (out / "concepts" / "boundary-layer.md").read_text(encoding="utf-8")
    assert "**Leads to:** [Reynolds number](reynolds-number.md" in layer
    assert "![A layer](../_figures/concepts/figures/layer.svg)" in layer
    assert (out / "_figures" / "concepts" / "figures" / "layer.svg").is_file()
    assert "The [Reynolds number](reynolds-number.md" in layer  # named in its text, so linked
    assert "A thin layer" in layer and "[thin layer" not in layer  # and never to itself
    listed = (out / "concepts" / "index.md").read_text(encoding="utf-8")
    assert listed.index("## Flow") < listed.index("## Groups")
    assert "- **[Reynolds number](reynolds-number.md)** $\\mathrm{Re}$: The ratio of inertia" in listed


def test_a_page_still_to_be_written_is_left_out(library, tmp_path):
    root, read = library
    _write(root / "concepts", "viscosity.md", "---\ntitle: Viscosity\nsummary: TODO\n---\n")
    _write(root / "flow" / "theory", "cylinders.md", "---\nsummary: TODO\n---\n")
    out = tmp_path / "out"
    _write(root / "concepts", "boundary-layer.md", LAYER.replace("A thin layer.", "A thin layer, set by [viscosity](viscosity.md)."))
    _docs.write(out, read())
    assert not (out / "concepts" / "viscosity.md").exists()
    assert "set by viscosity." in (out / "concepts" / "boundary-layer.md").read_text(encoding="utf-8")  # no link to it yet
    assert "Cylinders in a stream." in (out / "flow-cylinders.md").read_text(encoding="utf-8")  # the page's own line
    messages = [message for _, message in _docs.theory_problems(read())]
    assert sum("isn't written yet" in message for message in messages) == 2


def test_pages_that_are_gone_are_removed(library, tmp_path):
    root, read = library
    out = tmp_path / "out"
    _docs.write(out, read())
    assert (out / "concepts" / "boundary-layer.md").is_file() and (out / "_slides" / "concept-boundary-layer.html").is_file()
    (root / "concepts" / "boundary-layer.md").unlink()
    _write(root / "concepts", "reynolds-number.md", REYNOLDS.replace("builds_on: [boundary-layer]\n", "")
           .replace("[boundary layer](boundary-layer.md)", "boundary layer"))
    assert _docs.write(out, read()) != []
    assert not (out / "concepts" / "boundary-layer.md").exists()
    assert not (out / "_slides" / "concept-boundary-layer.html").exists()
    assert _docs.write(out, read()) == []  # and nothing is written twice


def test_what_leads_nowhere_is_reported(library):
    root, read = library
    _write(root / "concepts", "reynolds-number.md", REYNOLDS.replace("[boundary-layer]", "[boundary-layer, inertia]")
           .replace("flow.reynolds_number", "flow.reynolds").replace("../flow/cylinder.toml", "../flow/sphere.toml"))
    _write(root / "concepts", "wall-layer.md", "---\ntitle: Wall layer\nsummary: A layer at a wall.\n"
                                               "terms: [boundary layer]\napplies_to: [regime=wavy]\n---\n")
    _write(root / "flow" / "theory", "spheres.md", "---\nsummary: Spheres.\n---\n")
    messages = [message for _, message in _docs.theory_problems(read())]
    for expected in ("builds_on names 'inertia'", "formulas names 'flow.reynolds'", "it links '../flow/sphere.toml'",
                     "the term 'boundary layer' is boundary-layer's too", "applies_to has regime=wavy",
                     "has no page named 'spheres'"):
        assert any(expected in message for message in messages), (expected, messages)


# ------------------------------------------------------------- slides


def test_a_theory_page_plays_as_slides(library, tmp_path):
    root, read = library
    out = tmp_path / "out"
    _docs.write(out, read())
    slides = (out / "_slides" / "concept-boundary-layer.html").read_text(encoding="utf-8")
    assert slides.count('<section class="kj-step"') == 2  # a step for each section
    assert "The thin layer of fluid against a surface." in slides  # its summary, under its title
    assert "only-pic" in slides and "only-text" in slides  # a picture alone, and text alone: no cell
    assert "The cell so far" not in slides
    assert 'id="kj-mathjax"' not in slides  # no math in it, so no MathJax
    page = (out / "concepts" / "boundary-layer.md").read_text(encoding="utf-8")
    assert '<a href="../_slides/concept-boundary-layer.html">' in page
    # an introduction's example is shown as it's written, its code not run; links to files are their words
    topic = (out / "_slides" / "flow-cylinders.html").read_text(encoding="utf-8")
    assert "a boundary layer, in code" in topic and "Where to go from here" not in topic
    assert "reynolds-number.md" not in topic and "Reynolds number" in topic
    # a page of one section has no slides
    assert not (out / "_slides" / "flow.html").exists()


def test_a_slides_picture_is_labelled_by_the_start_of_its_description():
    long = "A wall of two layers, A and B, between a hot fluid and a cold one, with the temperature drawn across it and a circuit"
    assert _docs._short(long) == "A wall of two layers, A and B, between a hot fluid and a cold one"
    assert _docs._short("A boundary layer on a flat plate") == "A boundary layer on a flat plate"
    cut = _docs._short("The Moody chart: " + "a very long description " * 6)  # no clause ends late enough: a word's end
    assert cut.startswith("The Moody chart: a very long description") and len(cut) <= 90 and not cut.endswith(" ")
    assert len(_docs._short("word " * 60)) <= 90


def test_a_page_whose_examples_are_run_where_its_written_runs_nothing_as_a_walkthrough():
    from kilojoule.walkthrough import _page

    text = "# Title\n\n## One\n\n```python\nx = 1\n```\n\n<!-- kj:output -->\n> [!example] Output\n>\n> 1\n<!-- kj:end -->\n"
    guide = _page.parse(text, "guide")
    assert not guide.runs and not guide.steps[0].adds and "x = 1" in guide.steps[0].text
    assert _page.parse(text.replace("<!-- kj:output -->", "").replace("<!-- kj:end -->", ""), "steps").steps[0].adds
    shown = _page.markdown()("> [!example] Output\n>\n> The result.\n\n> [!note]\n> Take care.")
    assert "<strong>Output</strong>" in shown and "<strong>Note</strong>" in shown and "[!" not in shown


def test_a_recordings_line_is_the_slides_and_not_the_pages(library, tmp_path):
    root, read = library
    _write(root / "concepts", "boundary-layer.md", LAYER.replace("A thin layer.", "![narration](boundary-layer/what.mp3)\n\n    A thin layer."))
    (root / "concepts" / "boundary-layer").mkdir()
    (root / "concepts" / "boundary-layer" / "what.mp3").write_bytes(b"ID3 not really sound")
    out = tmp_path / "out"
    _docs.write(out, read())
    assert "narration" not in (out / "concepts" / "boundary-layer.md").read_text(encoding="utf-8")
    assert "audio/mpeg" in (out / "_slides" / "concept-boundary-layer.html").read_text(encoding="utf-8")
    assert _docs.theory_problems(read()) == []


# ------------------------------------------------------------- the built-in sets' own


def test_the_built_in_theory_pages_have_no_problems():
    assert [f"{where}: {message}" for where, message in _docs.theory_problems(builtin_sets())] == []


def test_every_built_in_topic_has_an_introduction_and_every_subject_an_overview():
    missing = []
    for formula_set in builtin_sets():
        if not len(formula_set) or formula_set.parent is not None:
            continue
        for page in (None, *formula_set.pages):
            if _theory.set_intro(formula_set, page) is None:
                missing.append(f"{formula_set.name}: {page.name if page else 'index'}")
    assert missing == []


def test_an_introduction_has_an_example_and_a_way_to_choose():
    lacking = []
    for formula_set in builtin_sets():
        for page in formula_set.pages:
            intro = _theory.set_intro(formula_set, page)
            if intro is None:
                continue
            for heading in ("## Choosing a formula", "## Example", "## Where to go from here"):
                if heading not in intro.body:
                    lacking.append(f"{formula_set.name}/{page.name}: {heading}")
            if "<!-- kj:output -->" not in intro.body:
                lacking.append(f"{formula_set.name}/{page.name}: an example the guide tool runs")
    assert lacking == []


def test_no_concept_builds_on_itself_through_others():
    concepts, _ = _docs.find_concepts(builtin_sets())
    above = {concept.name: set(concept.builds_on) for concept in concepts}

    def reaches(name, target, seen=()):
        return any(up == target or (up not in seen and reaches(up, target, (*seen, up))) for up in above.get(name, ()))

    assert [name for name in above if reaches(name, name)] == []


def test_every_built_in_concept_is_reached():
    # a concept no formula uses, none builds on and no introduction names is a page nothing leads to
    sets = builtin_sets()
    pages, _, site = _docs.build(None, sets, play=False)
    named = {name for concept in site.concepts for name in concept.builds_on}
    for formula_set in sets:
        for page in (None, *formula_set.pages):
            intro = site.intro(formula_set, page)
            named |= set(intro.builds_on) if intro is not None else set()
    text = "\n".join(text for file, text in pages.items() if not file.startswith("concepts/"))
    alone = [c.name for c in site.concepts
             if c.name not in named and not site.used.get(c.name) and f"concepts/{c.name}.md" not in text]
    assert alone == []
    assert site.problems == []


def test_the_theory_pages_examples_are_built_and_their_math_is_drawn_on_github():
    import build_guides
    import check_theory

    assert [f"{path.name}: {message}" for path, message in check_theory.math_problems()] == []
    for path in check_theory.theory_files():
        lines, cells = build_guides.read(path.read_text(encoding="utf-8"))
        for cell in cells:
            if cell.output is not None:
                first, last = cell.output
                assert last > first + 1, f"{path.name}, line {first + 1}: an output that was never built"


def test_the_docs_build_styles_a_block_by_the_comment_before_it():
    from types import SimpleNamespace

    pytest.importorskip("docutils")  # with Sphinx, the docs extra

    from docutils import nodes
    from docutils.utils import new_document

    from kilojoule.formulas._sphinx import anchors_transform

    document = new_document("page.md")
    document += nodes.raw("", "<!-- kj:as chips -->", format="html")
    document += nodes.paragraph("", "Concepts: one, two")
    document += nodes.raw("", "<!-- kj:output -->", format="html")  # the guide tool's comment: not one of these
    document += nodes.paragraph("", "What a cell gave")
    document.myst_slugs = {}
    document.settings.env = SimpleNamespace(docname="formulas/concepts/one", metadata={"formulas/concepts/one": {}},
                                            config=SimpleNamespace(kilojoule_formulas_dir="formulas"))
    anchors_transform()(document).apply()
    assert [type(node).__name__ for node in document.children] == ["paragraph", "raw", "paragraph"]
    assert document[0]["classes"] == ["kj-chips"] and document[2]["classes"] == []


def test_the_theory_pages_front_matter_is_yaml_as_any_reader_takes_it():
    # the front matter is read here by kiloJoule's own reader; Obsidian and GitHub read it as YAML
    yaml = pytest.importorskip("yaml")
    import check_theory

    differ = []
    for path in check_theory.theory_files():
        text = path.read_text(encoding="utf-8")
        fields, _ = _theory.front_matter(text, path.name)
        try:
            strict = yaml.safe_load(text.split("---", 2)[1])
        except yaml.YAMLError as error:
            differ.append(f"{path.name}: {str(error).splitlines()[0]}")
            continue
        if strict != fields:
            differ.append(f"{path.name}: {sorted(k for k in fields if strict.get(k) != fields[k])}")
    assert differ == []
