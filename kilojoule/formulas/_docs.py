"""Documentation pages for formula sets

:func:`write` writes a Markdown page for each set, with its ``applies_to``
values as a table at the top and then a section for each formula: the general form,
note, cases, range, assumptions, symbols, options, instructions, sources
and the code it copies out as. A set with subsets lists them; a set whose
``extends`` files add to other sets' formulas (a textbook's equation
numbers) lists what each adds. An index page lists the sets that aren't
subsets.

A set that lists pages in its ``set.toml`` (:class:`~kilojoule.formulas._sets.Page`)
gets a page for each, ``<set>-<page>.md``, with the sections of the formulas
on it; the set's own page then lists the pages and every formula, each
linked to its section.

A set teaches as well as lists (:mod:`kilojoule.formulas._theory`): a set's
page opens with its overview and each topic page with its introduction, read
from the set's ``theory`` folder, and the concepts in the ``concepts`` folder
beside the sets get a page each, in ``concepts/``. Every page starts with the
path down to it, and every formula's section names the page it's on and
links the concepts it uses, so there's a way up from wherever a reader lands.

The pages are MyST Markdown (math in ``$…$`` and ``$$…$$``), which Sphinx,
Obsidian and GitHub all show. Two things write them:

- the Sphinx extension :mod:`kilojoule.formulas._sphinx`, for the built-in
  sets, each time kiloJoule's docs are built, so the docs can't disagree
  with the files;
- ``kilojoule formulas docs OUT [PATH ...]``, for any set (a
  user's or a course's).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote

from . import _figures, _texts, _theory
from ._formula import _format_value, _render_latex, _units_markdown
from ._formula import textbook_of
from ._sets import additions_markdown

if TYPE_CHECKING:
    from ._formula import Formula
    from ._sets import FormulaSet, Page
    from ._theory import Concept, Concepts, Intro

#: the front matter line that marks a page this module wrote
GENERATED = "generated: kilojoule formulas docs (don't edit; edit the formula files)"
#: the line with the command's name as Python runs the module: a page with it is known as this one's too
_GENERATED_BEFORE = GENERATED.replace("kilojoule formulas", "python -m " + "kilojoule.formulas")


def _equation_latex(formula):
    """The formula's general form as a ``$$`` block (``aligned``, which
    every renderer takes inside ``$$``)"""
    from .. import display

    equation = display.Equation(formula, hide=True, namespace={}, note=False)
    rows = equation._plain_rows("s")
    body = " \\\\\n".join(rows)
    if "&" not in body:
        body = body.replace("=", "&=", 1)
    return f"$$\n\\begin{{aligned}}\n{body}\n\\end{{aligned}}\n$$"


def _text(value):
    return _cell(_texts.escaped(str(value)))


def _cell(markdown):
    """Markdown for a table's cell: a ``|`` ends one, in math too"""
    return markdown.replace("|", "\\|")


def _name(formula):
    """A formula's name, with the variables in it as math"""
    return _cell(formula._text_markdown(formula.name))


def _yaml(text):
    """A title as a value of a page's front matter: in quotes when YAML
    would read it as something else (``External flow: drag and lift``)"""
    plain = re.fullmatch(r"[^\s\-?:,\[\]{}#&*!|>'\"%@`][^\n]*", text) and ": " not in text and " #" not in text \
        and not text.endswith(":")
    return text if plain else json.dumps(text, ensure_ascii=False)


def page_file(formula_set: FormulaSet, page: Page | None = None) -> str:
    """The name of the file of a set's page: its own, or one of its topic pages'"""
    return f"{formula_set.name}.md" if page is None else f"{formula_set.name}-{page.name}.md"


def _files(sets):
    """Each formula's page file, by its full ID, for the sets being written"""
    return {formula.qualified_id: page_file(formula_set, formula_set.page_of(formula))
            for formula_set in sets for formula in formula_set if formula.set == formula_set.name}


def _target(formula, here, files):
    """Where a link on the page `here` finds a formula's section: on the page itself, or on
    another of the pages being written; ``None`` if it's on none of them"""
    file = (files or {}).get(formula.qualified_id)
    if file is None:
        return None
    if file == here:
        return f"#{formula.anchor}"
    # from a page in a folder of its own (a concept's), the way up comes first
    return posixpath.relpath(file, posixpath.dirname(here or "") or ".") + f"#{formula.anchor}"


def _see_also(formula, name, here=None, files=None):
    """A ``see_also`` entry as a link: to its section, on this page or on
    another page being written, else to its docs page if it has one"""
    from ._sets import library

    try:
        other = library.related(formula, name)
    except LookupError:
        return f"`{name}`"
    target = _target(other, here, files)
    if target is None and other.set == formula.set:
        target = f"#{other.anchor}"  # a section by itself: the set's others are beside it
    if target is not None:
        tail = "" if other.set == formula.set else f" `{other.qualified_id}`"
        return f"[{_name(other)}]({target})" + tail
    if other.docs_url:
        return f"[{_name(other)}]({other.docs_url}) `{other.qualified_id}`"
    return f"{_name(other)} `{other.qualified_id}`"


def _figure_anchor(formula, number):
    """The ID of a formula's figure on its set's page"""
    return f"{formula.anchor}-figure-{number}"


#: the first page's file, and its title when the build gives none
HOME, HOME_TITLE = "index.md", "Formulas and theory"
#: the page that lists the concepts
CONCEPTS_FILE = f"{_theory.CONCEPTS}/{_theory.INDEX}"
#: what pictures a page shows are named by
_PICTURES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")


def _unwritten(summary):
    """Whether a theory page is still to be written: its summary says ``TODO``"""
    return summary.strip().upper().startswith("TODO")


def _as(kind):
    """A comment that says what the block after it is (``path``, ``lead``,
    ``chips``, ``topics``, ``glossary``, ``about``, ``turn``), which the
    built docs style it by (:mod:`kilojoule.formulas._sphinx`); where the
    page is read as Markdown it shows nothing"""
    return [f"<!-- kj:as {kind} -->", ""]


class Site:
    """What the pages of one docs build share: which page every formula,
    concept and introduction is on, so each page can link the others, and
    what's been found on the way (the concepts each formula uses, the
    pictures to copy, the links that lead nowhere)

    :param sets: the sets being written
    :param concepts: the concepts being written (default: none)
    :param out: the folder the pages go into, which a link to a file
        outside the pages is written from
    :param title: the first page's title
    :param walkthroughs: where the built walkthroughs are, from the folder
        of the pages (``"../_static/walkthroughs"``); with none, a page that
        names a walkthrough doesn't show it
    """

    def __init__(self, sets: list[FormulaSet], concepts: Concepts | None = None, out: str | Path | None = None,
                 title: str = HOME_TITLE, walkthroughs: str | None = None) -> None:
        self.sets = list(sets)
        self.files = _files(self.sets)
        self.concepts = concepts if concepts is not None else _theory.Concepts()
        self.out = Path(out).resolve() if out is not None else None
        self.title = title
        self.walkthroughs = walkthroughs.rstrip("/") if walkthroughs else None
        #: destination in the pages' folder -> the picture to copy there
        self.copies = {}
        #: ``(file, message)`` for each link or name that leads nowhere
        self.problems = []
        #: a concept's name -> the formulas that use it, in the order they're written
        self.used = {}
        #: a page's file -> the file of its slides, for the theory pages that play as slides
        self.slides = {}
        #: the files of the concepts still to be written: a link to one is left as its words
        self.unwritten = set()
        self._linkers = {}
        self._intros = {}
        #: a source file -> the page it becomes, and the anchor in it
        self.sources = {}
        for concept in self.concepts:
            if concept.path is not None:
                self.sources[concept.path] = (concept.file, "")
        if self.concepts.path is not None:
            self.sources[self.concepts.path / _theory.INDEX] = (CONCEPTS_FILE, "")
        for formula_set in self.sets:
            for page in (None, *formula_set.pages):
                self.intro(formula_set, page)
                intro = self._intros[formula_set.name, page.name if page is not None else None]
                if intro is not None and intro.path is not None:
                    self.sources[intro.path] = (page_file(formula_set, page), "")
            if formula_set.path:
                self.sources[(Path(formula_set.path) / "set.toml").resolve()] = (page_file(formula_set), "")
            for formula in formula_set:
                if formula.set == formula_set.name and formula.source_file:
                    self.sources[Path(formula.source_file).resolve()] = (
                        self.files[formula.qualified_id], formula.anchor)

    def intro(self, formula_set: FormulaSet, page: Page | None = None) -> Intro | None:
        """A set's overview, or the introduction of one of its pages, if it
        has one that's written (one whose summary is ``TODO`` isn't yet)"""
        key = (formula_set.name, page.name if page is not None else None)
        if key not in self._intros:
            try:
                self._intros[key] = _theory.set_intro(formula_set, page)
            except _theory.TheoryError as error:
                self.problems.append((None, str(error)))
                self._intros[key] = None
        intro = self._intros[key]
        return None if intro is None or _unwritten(intro.summary) else intro

    @staticmethod
    def href(here: str, file: str, anchor: str = "") -> str:
        """The address of the page `file` (and an anchor in it), on the page `here`"""
        if file == here:
            return f"#{anchor}" if anchor else file.rsplit("/", 1)[-1]
        address = posixpath.relpath(file, posixpath.dirname(here) or ".")
        return quote(address) + (f"#{anchor}" if anchor else "")

    def concept_link(self, concept: Concept, here: str, text: str | None = None) -> str:
        """A link to a concept's page, which shows its summary when pointed at"""
        return f'[{text or concept.title}]({self.href(here, concept.file)} "{_theory.plain(concept.summary)}")'

    def linker(self, here: str) -> _theory.Linker:
        """What links the concepts named in the texts of the page `here`"""
        folder = posixpath.dirname(here)
        if folder not in self._linkers:
            self._linkers[folder] = _theory.Linker(self.concepts, lambda concept: self.href(here, concept.file))
        return self._linkers[folder]

    def path(self, here: str, *up: tuple[str, str], last: str = "") -> list[str]:
        """The line that opens a page: the pages above it, each a link, down to its own title

        :param up: ``(title, file)`` of each page between the first page and this one; a file can
            end with ``#`` and an anchor
        """
        steps = [f"[{_text(title)}]({self.href(here, *file.partition('#')[::2])})"
                 for title, file in ((self.title, HOME), *up)]
        return [*_as("path"), " › ".join([*steps, _text(last)] if last else steps), ""]

    def set_title(self, formula_set: FormulaSet) -> str:
        return formula_set.title or formula_set.name

    def place(self, formula: Formula, here: str) -> str:
        """Where a formula is, as links: its set's page, then its topic's"""
        formula_set = next((s for s in self.sets if s.name == formula.set), None)
        if formula_set is None:
            return ""
        steps = [f"[{_text(self.set_title(formula_set))}]({self.href(here, page_file(formula_set))})"]
        page = formula_set.page_of(formula)
        if page is not None:
            steps.append(f"[{_text(page.title)}]({self.href(here, page_file(formula_set, page))})")
        return " › ".join(steps)

    def chips(self, names: tuple, here: str, label: str, where: str = "") -> list[str]:
        """A line of links to the concepts named, after a label in bold"""
        found = []
        for name in names:
            concept = self.concepts.get(name)
            if concept is None:
                self.problems.append((where or here, f"{label.lower()} names {name!r}, which isn't a concept"))
            else:
                found.append(self.concept_link(concept, here))
        return [*_as("chips"), f"**{label}:** " + " · ".join(found), ""] if found else []

    def play(self, here: str) -> list[str]:
        """The link that plays a theory page as slides, if the build made them"""
        if here not in self.slides:
            return []
        return [f'<p class="kj-play"><a href="{self.href(here, self.slides[here])}">▶ Play this page as slides</a></p>',
                ""]

    def frame(self, name: str, here: str, title: str) -> list[str]:
        """A walkthrough in a frame, if the build knows where the built ones are"""
        if not name or not self.walkthroughs:
            return []
        address = self.href(here, f"{self.walkthroughs}/{name}.html")
        said = _theory.plain(title).replace("<", "").replace(">", "")
        return [f'<iframe class="kj-walkthrough" src="{address}" title="Walkthrough: {said}" loading="lazy" '
                'style="width: 100%; height: 720px; border: 1px solid #d9dee4; border-radius: 6px;"></iframe>', "",
                f'<p class="kj-open"><a href="{address}">Open the walkthrough in a window of its own</a></p>', ""]

    # -------------------------------------------------------- a theory file's text

    def _copy(self, source):
        """Where a picture goes in the pages' folder: with its set's, or the concepts'"""
        roots = [(s.name, Path(s.path).resolve()) for s in self.sets if s.path]
        if self.concepts.path is not None:
            roots.append((_theory.CONCEPTS, self.concepts.path))
        for name, root in sorted(roots, key=lambda r: len(str(r[1])), reverse=True):
            if source.is_relative_to(root):
                destination = f"{FIGURES}/{name}/{source.relative_to(root).as_posix()}"
                break
        else:
            destination = f"{FIGURES}/other/{source.name}"
        self.copies[destination] = source
        return destination

    def body(self, text: str, source: Path | None, here: str, itself: str = "") -> str:
        """A theory file's text as its page shows it: each link to another
        file leads to the page that file becomes, each picture is one the
        pages hold, and the first mention of each concept is a link to it

        :param source: the file the text is from, which its links are relative to
        :param here: the page it's shown on
        :param itself: the name of the concept the text is about, which isn't linked
        """
        linked = {itself} if itself else set()
        text = _theory.unrecorded(text)

        def address(target, picture):
            if re.match(r"[a-z][a-z0-9+.-]*:|#", target, re.I) or source is None:
                return target
            path, mark, fragment = target.partition("#")
            found = (source.parent / unquote(path)).resolve()
            if found in self.sources and not picture:
                file, anchor = self.sources[found]
                if file.startswith(_theory.CONCEPTS + "/") and file != CONCEPTS_FILE:
                    linked.add(posixpath.basename(file)[:-len(".md")])
                return self.href(here, file, fragment or anchor)
            if not found.is_file():
                self.problems.append((source, f"it links {target!r}, and there's no such file"))
                return target
            if found in self.unwritten:
                return None
            if picture or found.suffix.lower() in _PICTURES:
                return self.href(here, self._copy(found))
            if self.out is None:
                return target
            there = os.path.relpath(found, (self.out / here).parent).replace(os.sep, "/")
            return quote(there) + mark + fragment

        text = _theory.relinked(text, address)
        linker = self.linker(here)
        pieces = []
        for is_prose, piece in _theory.prose(text):
            if not is_prose:
                pieces.append(piece)
                continue
            lines, held = [], False  # held: inside display math, or what a cell gave
            for line in piece.split("\n"):
                bare = line.lstrip("> ").strip()
                if bare.startswith("<!-- kj:output"):
                    held = True
                elif bare.startswith("<!-- kj:end"):
                    held = False
                elif not held and bare.startswith("$$") and not (len(bare) > 2 and bare.endswith("$$")):
                    held = "math"
                elif held == "math":
                    held = False if bare.endswith("$$") else held
                elif not held and not bare.startswith(("#", "<!--", "<")):
                    line = linker.link(line, linked)
                lines.append(line)
            pieces.append("\n".join(lines))
        return "\n".join(pieces)


def formula_section(formula: Formula, level: int = 2, figure_paths: dict[Path, str] | None = None,
                    chart_paths: list[str] | None = None, here: str | None = None,
                    files: dict[str, str] | None = None, site: Site | None = None) -> str:
    """A formula's section: everything about it

    :param figure_paths: figure path -> where the page finds it (default:
        the file as the formula gives it)
    :param chart_paths: where the page finds each of its charts, in order
        (default: none, and its charts are listed by caption)
    :param here: the file of the page the section is on
    :param files: the page file of each formula being written, by full ID
        (:func:`write` gives it), so a link to another formula finds its
        page
    :param site: the build the section is part of: with one, the section
        says where the formula is (its set's page and its topic's), links
        the concepts its texts, symbols and ``applies_to`` values name, and
        lists them
    """
    latex = formula._latex_names()
    linker = site.linker(here) if site is not None and here else None
    seen, used = set(), []
    if site is not None:  # the concepts it defines come first
        used += [c for c in site.concepts if formula.qualified_id in c.formulas]

    def said(markdown, every=False):
        """A text of the section, with the concepts it names linked: each once, or `every` time"""
        return linker.link(markdown, seen, every, used) if linker is not None else markdown
    # an anchor search results and formulas link to (formula.docs_url),
    # invisible where the page is read as Markdown
    lines = [f'<a id="{formula.anchor}"></a>', "", f"{'#' * level} {formula._text_markdown(formula.name)}", ""]
    # its kind links the page that says what a kind is, which every formula would otherwise be listed as using
    kind = linker.value("kind", formula.kind, set_name=formula.set) if linker is not None else formula.kind
    about = [f"`{formula.qualified_id}`", kind]
    if formula.aliases:
        about.append("also " + ", ".join(formula._text_markdown(a) for a in formula.aliases))
    if site is not None and here and site.place(formula, here):
        about.append(site.place(formula, here))
        lines += _as("about")
    lines += [" · ".join(about), ""]
    if formula.description:
        lines += [said(formula._text_markdown(formula.description)) + ".", ""]
    lines += [_equation_latex(formula), ""]
    where = formula._where_markdown(None)
    if where:
        lines += [where, ""]
    if formula.function_of:
        lines += [formula._function_of_markdown(), ""]
    for note in formula.notes:
        lines += [said(formula._text_markdown(note)), ""]
    if formula._has_cases_table:
        lines += [formula._cases_table(), ""]
    figures = formula.figures
    for number, figure in enumerate(figures, 1):
        link = (figure_paths or {}).get(figure.path, figure.file).replace(" ", "%20")
        # an anchor the symbol table links to
        lines += [f'<a id="{_figure_anchor(formula, number)}"></a>', "",
                  f"![{_text(figure.text)}]({link})", "", said(figure.caption_markdown(number)), ""]

    for number, chart in enumerate(formula._charts, 1):
        caption = f"**Chart {number}.** {formula._text_markdown(chart.caption)}"
        if chart_paths and number <= len(chart_paths):
            lines += [f"![{_text(chart.caption)}]({chart_paths[number - 1]})", "", caption, ""]
        else:
            lines += [caption + f" (`kj.formulas.{formula.id}.charts` draws it)", ""]

    def refer(name):
        shown = _figures.reference(figures.numbers(name), lambda n: f"#{_figure_anchor(formula, n)}")
        return f" {shown}" if shown else ""

    facts = []
    if formula.range:
        facts.append("**Range:** " + "; ".join(f"${c.latex(latex)}$" for c in formula.range))
    if formula.assumptions:
        facts.append("**Assumes:** " + "; ".join(said(formula._text_markdown(a)) for a in formula.assumptions))
    if formula.applies_to:
        def value(key, text):
            return linker.value(key, text, used, formula.set, _text(text)) if linker is not None else _text(text)

        facts.append("**Applies to:** " + "; ".join(
            f"{_text(k)} = {', '.join(value(k, v) for v in values)}" for k, values in formula.applies_to.items()))
    for name, choices in formula.options.items():
        facts.append(f"**Option** `{name}`: " + ", ".join(f"`{c!r}`" for c in choices) + refer(name))
    if formula.constants:
        facts.append("**Constants:** " + ", ".join(
            f"${_render_latex(n, latex)} = {_format_value(v)}$" for n, v in formula.constants.items()))
    lines += ["\n\n".join(facts), ""] if facts else []
    if formula.symbols:
        lines += ["| Symbol | | Units |", "|---|---|---|"]
        for name, symbol in formula.symbols.items():
            what = _cell(said(formula._text_markdown(symbol.quantity or symbol.description), every=True)) + refer(name)
            if name in formula.defaults:
                what = "; ".join(filter(None, [what, f"default {_text(_format_value(formula.defaults[name]))}"]))
            what = "; ".join(filter(None, [what, _cell(formula._intermediate_markdown(name))]))
            lines.append(f"| ${_render_latex(name, latex)}$ `{name}` | {what} | {_units_markdown(symbol.units)} |")
        lines.append("")
    for text in formula.all_instructions:
        lines += [said(formula._text_markdown(text)), ""]
    if used:
        lines += [*_as("chips"), "**Concepts:** " + " · ".join(site.concept_link(c, here) for c in used), ""]
        for concept in used:
            site.used.setdefault(concept.name, []).append(formula)
    if formula.see_also:
        lines += ["**See also:** " + ", ".join(_see_also(formula, name, here, files)
                                              for name in formula.see_also), ""]
    # a page is for every course, so its sources leave out textbooks, which
    # are listed apart, every one, whichever the docs were built with
    sources = [c for c in formula.citations if textbook_of(c.added_by) is None]
    if sources:
        lines += ["**Sources:**", ""]
        for citation in sources:
            text = str(citation.reference) if citation.reference is not None else f"{citation.key}?"
            if citation.where:
                text += f" ({citation.where})"
            if citation.added_by:
                text += f" [added by {citation.added_by}]"
            lines.append(f"- {_text(text)}")
        lines.append("")
    books = formula.textbook_citations
    if books:
        lines += ["**In textbooks:** " + "; ".join(
            _text(", ".join(filter(None, (c.reference.short if c.reference is not None else c.key, c.where))))
            + f" (`{textbook_of(c.added_by)}`)" for c in books)
            + ". A notebook cites one with `kj.setup(..., textbook=\"NAME\")`.", ""]
    if formula.computes:
        lines += ["In a notebook, replace each `...` (an argument commented out is optional; "
                  f"`kj.formulas.{formula.id}.template()` gives this too):", "",
                  "```python", formula.template().rstrip(), "```", ""]
        if formula.output is not None:
            try:
                code = formula.code().rstrip()
            except Exception:  # a formula code() can't write is still documented
                code = None
            if code:
                lines += [f"Without kiloJoule, `kj.formulas.{formula.id}.code()` writes it as plain Python:", "",
                          "```python", code, "```", ""]
    return "\n".join(lines)


def _applies_to_table(formula_set, formulas):
    """What `formulas` apply to, each value with how many of them, as a table's lines"""
    used = {}
    for formula in formulas:
        for key, values in formula.applies_to.items():
            for value in values:
                used.setdefault(key, {}).setdefault(value, 0)
                used[key][value] += 1
    vocabulary = dict(formula_set.applies_to)
    for key in used:
        vocabulary.setdefault(key, tuple(used[key]))
    if not used:
        return []
    lines = ["| Applies to | Values (formulas) |", "|---|---|"]
    for key, values in vocabulary.items():
        counts = used.get(key, {})
        shown = ", ".join(f"{v} ({counts[v]})" for v in values if counts.get(v))
        if shown:
            lines.append(f"| `{key}` | {_text(shown)} |")
    return lines + [""]


def _formulas_table(formulas, here=None, files=None):
    """A table of `formulas`; with `files`, each name is a link to its section"""
    lines = ["| Formula | ID | Gives | Description |", "|---|---|---|---|"]
    for formula in formulas:
        gives = f"${_render_latex(formula.output, formula._latex_names())}$" if formula.output else "—"
        target = _target(formula, here, files) if files else None
        name = f"[{_name(formula)}]({target})" if target else _name(formula)
        lines.append(f"| {name} | `{formula.id}` | {gives} | {_cell(formula._text_markdown(formula.description))} |")
    return lines + [""]


def _count(number, word="formula"):
    return f"{number} {word}{'' if number == 1 else 's'}"


def _lead(intro, description):
    """A page's lead: its introduction's summary, which is prose as it's written, or else the
    description its set's file gives, whose names and expressions are shown as math"""
    if intro is not None and intro.summary:
        return _texts.escaped(intro.summary)
    return _texts.markdown(description) if description else ""


def _introduction(site, intro, here, title, label="Builds on"):
    """An introduction's part of a page: the concepts it builds on, its walkthrough, its text"""
    if intro is None:
        return []
    lines = site.chips(intro.builds_on, here, label, str(intro.path or here))
    lines += site.play(here)
    lines += site.frame(intro.walkthrough, here, title)
    if intro.body:
        lines += [site.body(intro.body, intro.path, here), ""]
    return lines


def _concepts_on(site, formulas, here):
    """The concepts the formulas of a page use, the most used first, as a line of links"""
    counts = {}
    for name, users in site.used.items():
        number = sum(1 for formula in formulas if formula in users)
        if number:
            counts[name] = number
    found = [site.concepts.get(name) for name in sorted(counts, key=lambda n: (-counts[n], n))]
    if not found:
        return []
    return [*_as("chips"), "**Concepts on this page:** " + " · ".join(site.concept_link(c, here) for c in found), ""]


def _turn(site, formula_set, page, here):
    """The line that closes a topic page: the topic before it, the set, the topic after it"""
    shown = [p for p in formula_set.pages if any(formula_set.page_of(f) == p for f in formula_set)]
    at = shown.index(page)
    steps = []
    if at > 0:
        steps.append(f"[← {_text(shown[at - 1].title)}]({page_file(formula_set, shown[at - 1])})")
    steps.append(f"[{_text(site.set_title(formula_set))}]({page_file(formula_set)})")
    if at + 1 < len(shown):
        steps.append(f"[{_text(shown[at + 1].title)} →]({page_file(formula_set, shown[at + 1])})")
    return [*_as("turn"), " · ".join(steps), ""]


def topic_page(formula_set: FormulaSet, page: Page, figure_paths: dict[Path, str] | None = None,
               chart_paths: dict[str, list[str]] | None = None, files: dict[str, str] | None = None,
               site: Site | None = None) -> str:
    """One of a set's topic pages: the path to it, its introduction if the
    set's ``theory`` folder has one, then its formulas, a table of them and
    a section each

    :param page: the :class:`~kilojoule.formulas._sets.Page`
    :param figure_paths: as :func:`formula_section` takes it
    :param chart_paths: formula ID -> where the page finds its charts
    :param files: as :func:`formula_section` takes it
    :param site: the build the page is part of (default: one of this set alone, with no concepts)
    """
    site = site if site is not None else Site([formula_set])
    files = files if files is not None else site.files
    here = page_file(formula_set, page)
    formulas = [f for f in formula_set if formula_set.page_of(f) == page]
    set_title = formula_set.title + (" formulas" if formula_set.title != formula_set.name else "")
    intro = site.intro(formula_set, page)
    lines = ["---", f"title: {_yaml(formula_set.title + ', ' + page.title)}", f"set: {formula_set.name}", f"page: {page.name}",
             GENERATED, "---", ""]
    lines += site.path(here, (site.set_title(formula_set), page_file(formula_set)), last=page.title)
    lines += [f"# {page.title}", ""]
    lead = _lead(intro, page.description)
    if lead:
        lines += [*_as("lead"), lead, ""]
    lines += _introduction(site, intro, here, page.title)
    sections = [formula_section(formula, level=3, figure_paths=figure_paths,
                                chart_paths=(chart_paths or {}).get(formula.id), here=here, files=files, site=site)
                for formula in formulas]
    lines += ["## Formulas", "",
              f"{len(formulas)} of the {len(formula_set)} formulas of "
              f"[{_text(set_title)}]({page_file(formula_set)}), the set `{formula_set.name}`. "
              f"`formulas.{formula_set.name}.where(...)` narrows the set by what its formulas apply to, "
              "or by a symbol's value.", ""]
    lines += _concepts_on(site, formulas, here)
    lines += _applies_to_table(formula_set, formulas)
    lines += _formulas_table(formulas, here, files)
    for section in sections:
        lines += [section, ""]
    lines += _turn(site, formula_set, page, here)
    return "\n".join(lines).rstrip() + "\n"


def set_page(formula_set: FormulaSet, figure_paths: dict[Path, str] | None = None, pages: set[str] | None = None,
             chart_paths: dict[str, list[str]] | None = None, files: dict[str, str] | None = None,
             site: Site | None = None) -> str:
    """A set's page: the path to it, its description and its overview (the
    set's ``theory/index.md``), its subsets, what it adds to other sets'
    formulas, its topic pages, its ``applies_to`` values as a table, and a
    table of its formulas. A set with no topic pages has a section for
    each formula here; one with them has only the formulas on no topic page

    :param figure_paths: as :func:`formula_section` takes it
    :param pages: the names of the sets with pages beside this one, which
        it links to; others are linked by their ``docs_url``
    :param chart_paths: formula ID -> where the page finds its charts
    :param files: as :func:`formula_section` takes it
    :param site: the build the page is part of (default: one of this set alone, with no concepts)
    """
    site = site if site is not None else Site([formula_set])
    files = files if files is not None else site.files
    here = page_file(formula_set)
    title = site.set_title(formula_set)
    intro = site.intro(formula_set)
    lines = ["---", f"title: {_yaml(title)}", f"set: {formula_set.name}", GENERATED, "---", ""]
    up = [(site.set_title(formula_set.parent), page_file(formula_set.parent))] if formula_set.parent else []
    lines += site.path(here, *up, last=title)
    lines += [f"# {title}", ""]
    lead = _lead(intro, formula_set.description)
    if lead:
        lines += [*_as("lead"), lead, ""]
    if formula_set.parent is not None:
        lines += [f"A subset of [{_text(formula_set.parent.title)}]({formula_set.parent.name}.md) "
                  f"`{formula_set.parent.name}`.", ""]
    lines += _introduction(site, intro, here, title, label="Start with")
    if formula_set.subsets:
        lines += ["| Subset | Formulas | Adds to | Description |", "|---|---|---|---|"]
        for sub in formula_set.subsets.values():
            lines.append(f"| [{_text(sub.title)}]({sub.name}.md) `{sub.name}` | {len(sub)} "
                         f"| {len(sub.additions)} | {_cell(_texts.markdown(sub.description))} |")
        lines += ["", "```{toctree}", ":hidden:", "", *(s.name for s in formula_set.subsets.values()),
                  "```", ""]
    book = textbook_of(formula_set.name)
    if book is not None and formula_set.parent is not None and formula_set.parent.name == "textbooks":
        lines += [f"A notebook cites it with `kj.setup(..., textbook=\"{book}\")`; without that, "
                  "the formulas cite no textbook.", ""]
    if formula_set.additions:
        lines += ["It adds to these formulas' sources, notes or figures:", "",
                  "| Formula | Adds |", "|---|---|"]
        for formula, fields in formula_set.additions:
            if _target(formula, here, files):
                name = f"[{_name(formula)}]({_target(formula, here, files)})"
            elif formula.set in (pages or ()):
                name = f"[{_name(formula)}]({formula.set}.md#{formula.anchor})"
            elif formula.docs_url:
                name = f"[{_name(formula)}]({formula.docs_url})"
            else:
                name = _name(formula)
            added = additions_markdown(formula, fields, formula_set.references)
            lines.append(f"| {name} `{formula.qualified_id}` | {_cell(added)} |")
        lines.append("")
    if not formula_set.formulas and (formula_set.subsets or formula_set.additions):
        return "\n".join(lines).rstrip() + "\n"
    here_only = list(formula_set)
    if formula_set.pages:
        placed = {page.name: [f for f in formula_set if formula_set.page_of(f) == page] for page in formula_set.pages}
        shown = [page for page in formula_set.pages if placed[page.name]]
        here_only = [f for f in formula_set if formula_set.page_of(f) is None]
        # a card for each topic, in the order to read them in
        lines += ["## Topics", "", *_as("topics")]
        for page in shown:
            described = [f"  {_texts.markdown(page.description)}  "] if page.description else []
            lines += [f"- [{_text(page.title)}]({page_file(formula_set, page)})  ", *described,
                      f"  *{_count(len(placed[page.name]))}*"]
        lines.append("")
        if here_only:
            lines += [f"{_count(len(here_only))} on no topic's page {'is' if len(here_only) == 1 else 'are'} "
                      "on this one, below.", ""]
        lines += ["```{toctree}", ":hidden:", "", *(page_file(formula_set, page)[:-len(".md")] for page in shown),
                  "```", ""]
    sections = [formula_section(formula, level=3, figure_paths=figure_paths,
                                chart_paths=(chart_paths or {}).get(formula.id), here=here, files=files, site=site)
                for formula in here_only]
    lines += ["## Formulas", ""]
    lines += [f"The set `{formula_set.name}`"
              + (f", version {formula_set.version}" if formula_set.version else "")
              + f": {len(formula_set)} formula{'s' if len(formula_set) != 1 else ''}. "
              f"`formulas.{formula_set.name}.where(...)` narrows it by what they apply to (below), "
              "or by a symbol's value.", ""]
    if not formula_set.pages:
        lines += _concepts_on(site, here_only, here)
    lines += _applies_to_table(formula_set, formula_set)
    # with topic pages, every formula's name links to its section, wherever that is
    lines += _formulas_table(formula_set, here, files)
    for section in sections:
        lines += [section, ""]
    return "\n".join(lines).rstrip() + "\n"


def concept_page(concept: Concept, site: Site) -> str:
    """A concept's page: the path to it, its summary, the concepts it
    builds on, its text, the formulas that define it, the formulas that
    use it (every one that names it, by topic) and the concepts it leads to
    """
    here = concept.file
    concepts = site.concepts
    group = (concept.group, f"{CONCEPTS_FILE}#{_slug(concept.group)}") if concept.group else None
    lines = ["---", f"title: {_yaml(concept.title)}", f"concept: {concept.name}", GENERATED, "---", ""]
    lines += site.path(here, (concepts.title, CONCEPTS_FILE), *([group] if group else []), last=concept.title)
    lines += [f"# {concept.title}", "", *_as("lead"), _texts.escaped(concept.summary), ""]
    lines += site.chips(concept.builds_on, here, "Builds on", str(concept.path or here))
    lines += site.play(here)
    lines += site.frame(concept.walkthrough, here, concept.title)
    if concept.body:
        lines += [site.body(concept.body, concept.path, here, itself=concept.name), ""]
    by_id = {f.qualified_id: f for s in site.sets for f in s if f.set == s.name}
    defined = []
    for name in concept.formulas:
        if name in by_id:
            defined.append(by_id[name])
        else:
            site.problems.append((concept.path or here, f"formulas names {name!r}, which isn't a formula "
                                                        "being written (give the set too: fluids.reynolds_number)"))
    if defined:
        lines += ["## Its formulas", ""] + _formulas_table(defined, here, site.files)
    users = [f for f in site.used.get(concept.name, ()) if f not in defined]
    if users:
        lines += ["## Formulas that use it", "",
                  f"{_count(len(users))}, on {'this page' if len({site.files[f.qualified_id] for f in users}) == 1 else 'these pages'}:", ""]
        for formula_set in site.sets:
            for page in (*formula_set.pages, None):
                found = [f for f in users if f.set == formula_set.name and formula_set.page_of(f) == page]
                if not found:
                    continue
                file = page_file(formula_set, page)
                title = site.set_title(formula_set) + (f": {page.title}" if page is not None else "")
                lines += [f"**[{_text(title)}]({site.href(here, file)})** ({len(found)}): " + " · ".join(
                    f"[{_name(f)}]({site.href(here, site.files[f.qualified_id], f.anchor)})" for f in found), ""]
    lines += site.chips(tuple(c.name for c in concepts.leads_to(concept)), here, "Leads to")
    return "\n".join(lines).rstrip() + "\n"


def _symbol(name):
    """A concept's symbol as math: a dimensionless group's letters upright (Re, not R times e), as
    the formulas write them, and so are an abbreviation's (NTU, NPSH)"""
    base = name.partition("_")[0]
    latex = _texts.name_latex(name)
    if base in _texts._UPRIGHT or (len(base) > 1 and base.isupper()):
        return latex.replace(base, f"\\mathrm{{{base}}}", 1) if latex.startswith(base) else latex
    return latex


def _slug(text):
    """A heading's anchor, as GitHub, Obsidian and MyST make it"""
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def concepts_page(site: Site) -> str:
    """The page that lists the concepts: each with its summary, under its group's heading"""
    concepts = site.concepts
    here = CONCEPTS_FILE
    lines = ["---", f"title: {_yaml(concepts.title)}", GENERATED, "---", ""]
    lines += site.path(here, last=concepts.title)
    lines += [f"# {concepts.title}", ""]
    if concepts.intro:
        lines += [site.body(concepts.intro, (concepts.path / _theory.INDEX) if concepts.path else None, here), ""]
    for group, found in concepts.grouped():
        lines += [f"## {group or 'Others'}", "", *_as("glossary")]
        for concept in found:
            symbol = f" ${_symbol(concept.symbol)}$" if concept.symbol else ""
            lines.append(f"- **[{_text(concept.title)}]({concept.name}.md)**{symbol}: {_texts.escaped(concept.summary)}")
        lines.append("")
    lines += ["```{toctree}", ":hidden:", "", *(c.name for c in sorted(concepts, key=lambda c: c.title.lower())),
              "```", ""]
    return "\n".join(lines)


def index_page(sets: list[FormulaSet], title: str = HOME_TITLE, guide: str | None = None,
               site: Site | None = None, toctree: bool = True) -> str:
    """The first page: the sets, each a card linking its page, and the concepts' groups

    :param guide: a link to the guide to formulas, if there is one
    :param site: the build the page is part of (default: one of these sets, with no concepts)
    :param toctree: list the sets' pages (and the concepts') as the pages
        under this one; ``False`` when the docs' own contents list them
    """
    site = site if site is not None else Site(sets, title=title)
    sets = [s for s in sets if s.parent is None]  # subsets are on their parent's page
    lines = ["---", f"title: {_yaml(title)}", GENERATED, "---", "", f"# {title}", ""]
    total = sum(len(s) for s in sets)
    lead = f"{_count(total)}, each with where it comes from and when it holds"
    if any(site.intro(s, page) is not None for s in sets for page in (None, *s.pages)):
        lead += ", and the theory behind them: an introduction to every topic, with a worked example"
        lead += ", and a page for every concept the formulas share" if site.concepts else ""
    lines += [*_as("lead"), lead + ".", ""]
    lines += ["## Subjects", "", *_as("topics")]
    for formula_set in sets:
        topics = len({p.name for f in formula_set if (p := formula_set.page_of(f))})
        if len(formula_set) or not formula_set.subsets:
            count = _count(len(formula_set)) + (f" on {_count(topics, 'page')}" if topics else "")
        else:
            count = _count(len(formula_set.subsets), "subset")
        described = [f"  {_texts.markdown(formula_set.description)}  "] if formula_set.description else []
        lines += [f"- [{_text(site.set_title(formula_set))}]({formula_set.name}.md)  ", *described, f"  *{count}*"]
    lines.append("")
    if site.concepts:
        lines += [f"## {site.concepts.title}", "",
                  f"[{_count(len(site.concepts), 'concept')}]({CONCEPTS_FILE}), each on a page of its own: what "
                  "it means, what it builds on, and every formula that uses it. A formula links to its concepts, "
                  "so there's a way from any formula back to the ideas under it.", "", *_as("chips"),
                  " · ".join(f"[{_text(group or 'Others')}]({CONCEPTS_FILE}#{_slug(group or 'Others')})"
                             for group, _ in site.concepts.grouped()), ""]
    lines += ["## In a notebook", "",
              "`kj.formulas.search(\"cylinder cross flow\")` finds a formula, `kj.formulas.NAME(...)` uses it, and "
              "a result shows the formula, its source and its range"
              + (f": see [Formulas]({guide})." if guide else "."), ""]
    if toctree:
        names = [s.name for s in sets] + ([CONCEPTS_FILE[:-len(".md")]] if site.concepts else [])
        lines += ["```{toctree}", ":hidden:", "", *names, "```", ""]
    return "\n".join(lines)


#: the folder in `out` that :func:`write` copies figures into (all its own)
FIGURES = "_figures"
#: the folder in `out` that the theory pages' slides go into (all its own)
SLIDES = "_slides"


#: a picture on a line of its own: what it shows, and its file
_PICTURE_LINE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)[ \t]*$", re.M)


def _short(text, limit=90):
    """The start of a picture's description, cut where a clause ends, for a label"""
    if len(text) <= limit:
        return text
    cut = max(text.rfind(mark, 0, limit) for mark in (": ", ", ", "; "))
    return (text[:cut] if cut > 30 else text[:text.rfind(" ", 0, limit)]).rstrip(" ,;:")


def slides(site: Site) -> dict[str, str]:
    """Each theory page as slides: a page of its own that plays the theory
    page a section at a time, with a recording for each section that has
    one (:mod:`kilojoule.walkthrough`)

    A theory page is written a section to an idea, so it is its own
    slides: a section's text is what's said, and its picture is what's
    shown. A page with fewer than two sections has none.

    :returns: the slides' HTML by their files' names, which it also notes
        in ``site.slides`` for the pages to link
    """
    from ..walkthrough import _page as player

    made = {}
    pages = [(concept.file, f"concept-{concept.name}", concept.title, concept.summary, concept.body, concept.path)
             for concept in site.concepts]
    for formula_set in site.sets:
        for page in (None, *formula_set.pages):
            intro = site.intro(formula_set, page)
            if intro is not None:
                file = page_file(formula_set, page)
                title = site.set_title(formula_set) if page is None else page.title
                lead = intro.summary or (formula_set.description if page is None else page.description)
                pages.append((file, file[:-len(".md")], title, lead, intro.body, intro.path))
    for here, name, title, summary, body, path in pages:
        if path is None or len(re.findall(r"^## ", body, re.M)) < 2:
            continue
        text = _theory.unlinked(_theory.without_section(body, "Where to go from here"))
        # a picture's text is its label on a slide: the start of it is enough there
        text = _PICTURE_LINE.sub(lambda m: f"![{_short(m.group(1))}]({m.group(2)})", text)
        try:
            walkthrough = player.parse(f"# {title}\n\n{summary}\n\n{text}\n", name)
            walkthrough.folder = str(path.parent)
            look = player.Look(walkthrough.theme, walkthrough.folder)
            page_html = player.page(walkthrough, [None] * len(walkthrough.steps), player.named(path),
                                    player.voices(walkthrough, path.parent), player.pictures(walkthrough, path.parent),
                                    path.parent, look, carried=False)
        except (player.WalkthroughError, OSError) as error:
            site.problems.append((path, f"it can't be played as slides: {error}"))
            continue
        made[f"{SLIDES}/{name}.html"] = page_html
        site.slides[here] = f"{SLIDES}/{name}.html"
    return made


def find_concepts(sets: list[FormulaSet]) -> tuple[Concepts, list[tuple]]:
    """The concepts that go with `sets`: those in the ``concepts`` folder
    beside the sets' folders

    :returns: ``(concepts, problems)``, as :func:`kilojoule.formulas._theory.read_concepts` gives them
    """
    folders = []
    for formula_set in sets:
        if formula_set.parent is None and formula_set.path:
            folder = Path(formula_set.path).resolve().parent / _theory.CONCEPTS
            if folder.is_dir() and folder not in folders:
                folders.append(folder)
    found, problems = _theory.Concepts(), []
    for folder in folders:
        read, notes = _theory.read_concepts(folder)
        problems += notes
        if not found.concepts:
            found = read
        else:  # a second folder's concepts join the first's
            found.concepts += [c for c in read if found.get(c.name) is None]
    return found, problems


def theory_problems(sets: list[FormulaSet], concepts: Concepts | None = None) -> list[tuple]:
    """What's wrong with the theory pages of `sets` and with the concepts,
    without building the formulas' pages: a link to a file that isn't
    there, a name that isn't a concept's or a formula's, a concept still
    to be written, two concepts that answer to one term

    :returns: ``(file, message)`` pairs
    """
    sets = list(sets)
    problems = []
    if concepts is None:
        concepts, problems = find_concepts(sets)
    site = Site(sets, concepts)
    site.problems += problems
    ids = {f.qualified_id for s in sets for f in s if f.set == s.name}
    keys = {(key, value) for s in sets for key, values in s.applies_to.items() for value in values}
    keys |= {(f"{s.name}.{key}", value) for s in sets for key, values in s.applies_to.items() for value in values}
    kinds = {f.kind for s in sets for f in s}
    terms = {}
    for concept in concepts:
        where = concept.path or concept.file
        if _unwritten(concept.summary):
            site.problems.append((where, "it isn't written yet (its summary says TODO)"))
        if re.search(r"[$`\[\]*]", concept.summary):
            site.problems.append((where, "its summary is plain text: no math, code, links or emphasis"))
        for name in concept.builds_on:
            if concepts.get(name) is None:
                site.problems.append((where, f"builds_on names {name!r}, which isn't a concept"))
            elif name == concept.name:
                site.problems.append((where, "builds_on names the concept itself"))
        for name in concept.formulas:
            if name not in ids:
                site.problems.append((where, f"formulas names {name!r}, which isn't a formula (give the set too: "
                                             "fluids.reynolds_number)"))
        for key, value in concept.applies_to:
            if (key, value) not in keys and not (key == "kind" and value in kinds):
                site.problems.append((where, f"applies_to has {key}={value}, which no set's applies_to has"))
        for term in concept.terms:
            other = terms.setdefault(_theory._loose(term), concept)
            if other is not concept:
                site.problems.append((where, f"the term {term!r} is {other.name}'s too"))
        site.body(concept.body, concept.path, concept.file, itself=concept.name)
    if concepts.intro and concepts.path is not None:
        site.body(concepts.intro, concepts.path / _theory.INDEX, CONCEPTS_FILE)
    for formula_set in sets:
        if not formula_set.path:
            continue
        folder = Path(formula_set.path) / _theory.THEORY
        known = {_theory.INDEX, *(f"{page.name}.md" for page in formula_set.pages)}
        for path in sorted(folder.glob("*.md")) if folder.is_dir() else ():
            if path.name not in known:
                site.problems.append((path, f"the set {formula_set.name!r} has no page named {path.stem!r}"))
        for page in (None, *formula_set.pages):
            intro = site.intro(formula_set, page)
            if intro is None:
                unwritten = site._intros[formula_set.name, page.name if page is not None else None]
                if unwritten is not None:
                    site.problems.append((unwritten.path, "it isn't written yet (its summary says TODO)"))
                continue
            here = page_file(formula_set, page)
            for name in intro.builds_on:
                if concepts.get(name) is None:
                    site.problems.append((intro.path, f"builds_on names {name!r}, which isn't a concept"))
            site.body(intro.body, intro.path, here)
    return site.problems


def build(out: str | Path | None, sets: list[FormulaSet], title: str = HOME_TITLE, guide: str | None = None,
          concepts: Concepts | None = None, walkthroughs: str | None = None,
          toctree: bool = True, play: bool = True) -> tuple[dict[str, str], dict[str, bytes], Site]:
    """The pages :func:`write` writes, without writing them

    :param play: also make each theory page's slides (:func:`slides`)

    :returns: ``(pages, files, site)``: each page's text by its file's
        name, each picture's bytes by where it goes, and the
        :class:`Site`, whose ``problems`` are the links that lead nowhere
    """
    sets = list(sets)
    problems = []
    if concepts is None:
        concepts, problems = find_concepts(sets)
    written = _theory.Concepts([c for c in concepts if not _unwritten(c.summary)], concepts.groups, concepts.intro,
                               concepts.title, concepts.path)
    site = Site(sets, written, out, title, walkthroughs)
    site.problems += problems
    site.unwritten = {c.path for c in concepts if _unwritten(c.summary) and c.path is not None}
    played = slides(site) if play else {}
    figures = {}  # destination -> source, relative to `out`
    charts = {}  # destination -> SVG text, relative to `out`
    pages = {}
    files = site.files
    for formula_set in sets:
        figure_paths = {}
        chart_paths = {}
        for formula in formula_set:
            if formula.set != formula_set.name or not formula._charts:
                continue
            from . import _charts

            for number, chart in enumerate(formula._charts, 1):
                destination = f"{FIGURES}/{formula_set.name}/charts/{formula.id}-{number}.svg"
                charts[destination] = _charts.svg(formula, chart)
                chart_paths.setdefault(formula.id, []).append(destination)
        for formula in formula_set:
            for figure in formula.figures:
                if figure.path in figure_paths:
                    continue
                folder = Path(formula_set.path) if formula_set.path else None
                if folder is not None and figure.path.is_relative_to(folder.resolve()):
                    relative = figure.path.relative_to(folder.resolve()).as_posix()
                else:  # added by another set
                    relative = f"{figure.added_by or 'other'}/{figure.path.name}"
                destination = f"{FIGURES}/{formula_set.name}/{relative}"
                figures[destination] = figure.path
                figure_paths[figure.path] = destination
        pages[page_file(formula_set)] = set_page(formula_set, figure_paths, {s.name for s in sets}, chart_paths,
                                                 files, site)
        for page in formula_set.pages:
            if any(formula_set.page_of(f) == page for f in formula_set):
                pages[page_file(formula_set, page)] = topic_page(formula_set, page, figure_paths, chart_paths, files,
                                                                 site)
    if site.concepts:  # after the formulas' pages, which find the concepts each formula uses
        for concept in site.concepts:
            pages[concept.file] = concept_page(concept, site)
        pages[CONCEPTS_FILE] = concepts_page(site)
    pages[HOME] = index_page(sets, title, guide, site, toctree)
    data = {name: source.read_bytes() for name, source in {**figures, **site.copies}.items()}
    data.update({name: text.encode("utf-8") for name, text in charts.items()})
    data.update({name: text.encode("utf-8") for name, text in played.items()})
    return pages, data, site


def write(out: str | Path, sets: list[FormulaSet], title: str = HOME_TITLE, guide: str | None = None,
          concepts: Concepts | None = None, walkthroughs: str | None = None, toctree: bool = True) -> list[Path]:
    """Write `sets`' pages, the concepts' and the first page into the folder
    `out`, each only if it changed (so Sphinx doesn't rebuild what didn't),
    copy their figures into ``out/_figures``, and remove pages and figures
    this module wrote for sets and concepts that are gone

    :param concepts: the concepts to write a page each for (default:
        those in the ``concepts`` folder beside the sets' folders)
    :param walkthroughs: where the built walkthroughs are, from `out`
    :param toctree: as :func:`index_page` takes it
    :returns: the paths written
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages, files, _ = build(out, sets, title, guide, concepts, walkthroughs, toctree)
    written = []
    for name, text in pages.items():
        path = out / name
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    for name, data in files.items():
        path = out / name
        if path.is_file() and path.read_bytes() == data:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        written.append(path)
    kept = {(out / name).resolve() for name in pages}
    for path in [*out.glob("*.md"), *(out / _theory.CONCEPTS).glob("*.md")]:
        if path.resolve() not in kept and _generated(path):
            path.unlink()
    copied = {(out / name).resolve() for name in files}
    for folder in (FIGURES, SLIDES):
        if not (out / folder).is_dir():
            continue
        for path in sorted((out / folder).rglob("*"), reverse=True):  # files before their folders
            if path.is_file() and path.resolve() not in copied:
                path.unlink()
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    return written


def _generated(path):
    """Whether this module wrote the page at `path` (its front matter says so)"""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return False
    front = text.split("---", 2)[1]
    return GENERATED in front or _GENERATED_BEFORE in front
