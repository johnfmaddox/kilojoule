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
import re
from pathlib import Path
from typing import TYPE_CHECKING

from . import _figures, _texts
from ._formula import _format_value, _render_latex, _units_markdown
from ._formula import textbook_of
from ._sets import additions_markdown

if TYPE_CHECKING:
    from ._formula import Formula
    from ._sets import FormulaSet, Page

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
    return f"#{formula.anchor}" if file == here else f"{file}#{formula.anchor}"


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


def formula_section(formula: Formula, level: int = 2, figure_paths: dict[Path, str] | None = None,
                    chart_paths: list[str] | None = None, here: str | None = None,
                    files: dict[str, str] | None = None) -> str:
    """A formula's section: everything about it

    :param figure_paths: figure path -> where the page finds it (default:
        the file as the formula gives it)
    :param chart_paths: where the page finds each of its charts, in order
        (default: none, and its charts are listed by caption)
    :param here: the file of the page the section is on
    :param files: the page file of each formula being written, by full ID
        (:func:`write` gives it), so a link to another formula finds its
        page
    """
    latex = formula._latex_names()
    # an anchor search results and formulas link to (formula.docs_url),
    # invisible where the page is read as Markdown
    lines = [f'<a id="{formula.anchor}"></a>', "", f"{'#' * level} {formula._text_markdown(formula.name)}", ""]
    about = [f"`{formula.qualified_id}`", formula.kind]
    if formula.aliases:
        about.append("also " + ", ".join(formula._text_markdown(a) for a in formula.aliases))
    lines += [" · ".join(about), ""]
    if formula.description:
        lines += [formula._text_markdown(formula.description) + ".", ""]
    lines += [_equation_latex(formula), ""]
    where = formula._where_markdown(None)
    if where:
        lines += [where, ""]
    if formula.function_of:
        lines += [formula._function_of_markdown(), ""]
    for note in formula.notes:
        lines += [formula._text_markdown(note), ""]
    if formula._has_cases_table:
        lines += [formula._cases_table(), ""]
    figures = formula.figures
    for number, figure in enumerate(figures, 1):
        link = (figure_paths or {}).get(figure.path, figure.file).replace(" ", "%20")
        # an anchor the symbol table links to
        lines += [f'<a id="{_figure_anchor(formula, number)}"></a>', "",
                  f"![{_text(figure.text)}]({link})", "", figure.caption_markdown(number), ""]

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
        facts.append("**Assumes:** " + "; ".join(formula._text_markdown(a) for a in formula.assumptions))
    if formula.applies_to:
        facts.append("**Applies to:** " + _text("; ".join(
            f"{k} = {', '.join(v)}" for k, v in formula.applies_to.items())))
    for name, choices in formula.options.items():
        facts.append(f"**Option** `{name}`: " + ", ".join(f"`{c!r}`" for c in choices) + refer(name))
    if formula.constants:
        facts.append("**Constants:** " + ", ".join(
            f"${_render_latex(n, latex)} = {_format_value(v)}$" for n, v in formula.constants.items()))
    lines += ["\n\n".join(facts), ""] if facts else []
    if formula.symbols:
        lines += ["| Symbol | | Units |", "|---|---|---|"]
        for name, symbol in formula.symbols.items():
            what = _cell(formula._text_markdown(symbol.quantity or symbol.description)) + refer(name)
            if name in formula.defaults:
                what = "; ".join(filter(None, [what, f"default {_text(_format_value(formula.defaults[name]))}"]))
            what = "; ".join(filter(None, [what, _cell(formula._intermediate_markdown(name))]))
            lines.append(f"| ${_render_latex(name, latex)}$ `{name}` | {what} | {_units_markdown(symbol.units)} |")
        lines.append("")
    for text in formula.all_instructions:
        lines += [formula._text_markdown(text), ""]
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


def topic_page(formula_set: FormulaSet, page: Page, figure_paths: dict[Path, str] | None = None,
               chart_paths: dict[str, list[str]] | None = None, files: dict[str, str] | None = None) -> str:
    """One of a set's topic pages: the sections of the formulas on it

    :param page: the :class:`~kilojoule.formulas._sets.Page`
    :param figure_paths: as :func:`formula_section` takes it
    :param chart_paths: formula ID -> where the page finds its charts
    :param files: as :func:`formula_section` takes it
    """
    here = page_file(formula_set, page)
    formulas = [f for f in formula_set if formula_set.page_of(f) == page]
    set_title = formula_set.title + (" formulas" if formula_set.title != formula_set.name else "")
    lines = ["---", f"title: {_yaml(formula_set.title + ', ' + page.title)}", f"set: {formula_set.name}", f"page: {page.name}",
             GENERATED, "---", "", f"# {page.title}", ""]
    if page.description:
        lines += [_texts.markdown(page.description), ""]
    lines += [f"{len(formulas)} of the {len(formula_set)} formulas of "
              f"[{_text(set_title)}]({page_file(formula_set)}), the set `{formula_set.name}`. "
              f"`formulas.{formula_set.name}.where(...)` narrows the set by what its formulas apply to, "
              "or by a symbol's value.", ""]
    lines += _applies_to_table(formula_set, formulas)
    lines += _formulas_table(formulas, here, files)
    for formula in formulas:
        lines += [formula_section(formula, figure_paths=figure_paths, chart_paths=(chart_paths or {}).get(formula.id),
                                  here=here, files=files), ""]
    return "\n".join(lines).rstrip() + "\n"


def set_page(formula_set: FormulaSet, figure_paths: dict[Path, str] | None = None, pages: set[str] | None = None,
             chart_paths: dict[str, list[str]] | None = None, files: dict[str, str] | None = None) -> str:
    """A set's page: its description, its subsets, what it adds to other
    sets' formulas, its ``applies_to`` values as a table, a table of its
    formulas, then a section for each. For a set with topic pages, the
    pages are listed, every formula in the table links to its section,
    and only the formulas on no topic page have their sections here

    :param figure_paths: as :func:`formula_section` takes it
    :param pages: the names of the sets with pages beside this one, which
        it links to; others are linked by their ``docs_url``
    :param chart_paths: formula ID -> where the page finds its charts
    :param files: as :func:`formula_section` takes it
    """
    here = page_file(formula_set)
    title = formula_set.title
    if formula_set.formulas and formula_set.title != formula_set.name:
        title += " formulas"  # not a book or a set of subsets: "Heat transfer formulas"
    lines = ["---", f"title: {_yaml(title)}", f"set: {formula_set.name}", GENERATED, "---", "",
             f"# {title}", ""]
    if formula_set.description:
        lines += [_texts.markdown(formula_set.description), ""]
    if formula_set.parent is not None:
        lines += [f"A subset of [{_text(formula_set.parent.title)}]({formula_set.parent.name}.md) "
                  f"`{formula_set.parent.name}`.", ""]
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
    lines += [f"The set `{formula_set.name}`"
              + (f", version {formula_set.version}" if formula_set.version else "")
              + f": {len(formula_set)} formula{'s' if len(formula_set) != 1 else ''}. "
              f"`formulas.{formula_set.name}.where(...)` narrows it by what they apply to (below), "
              "or by a symbol's value.", ""]
    here_only = list(formula_set)
    if formula_set.pages:
        placed = {page.name: [f for f in formula_set if formula_set.page_of(f) == page] for page in formula_set.pages}
        shown = [page for page in formula_set.pages if placed[page.name]]
        here_only = [f for f in formula_set if formula_set.page_of(f) is None]
        lines += ["Its formulas are on a page for each topic:", "", "| Page | Formulas | |", "|---|---|---|"]
        for page in shown:
            lines.append(f"| [{_text(page.title)}]({page_file(formula_set, page)}) | {len(placed[page.name])} "
                         f"| {_cell(_texts.markdown(page.description))} |")
        if here_only:
            lines.append(f"| Others, on this page (below) | {len(here_only)} | |")
        lines += ["", "```{toctree}", ":hidden:", "", *(page_file(formula_set, page)[:-len(".md")] for page in shown),
                  "```", ""]
    lines += _applies_to_table(formula_set, formula_set)
    # with topic pages, every formula's name links to its section, wherever that is
    lines += _formulas_table(formula_set, here, files if formula_set.pages else None)
    for formula in here_only:
        lines += [formula_section(formula, figure_paths=figure_paths, chart_paths=(chart_paths or {}).get(formula.id),
                                  here=here, files=files), ""]
    return "\n".join(lines).rstrip() + "\n"


def index_page(sets: list[FormulaSet], title: str = "Formula sets", guide: str | None = None) -> str:
    """The page listing the sets, linking each one's page

    :param guide: a link to the guide to formulas, if there is one
    """
    intro = "Every formula in these sets, generated from the formula files."
    if guide:
        intro += f" See [Formulas]({guide}) for how to use and add them."
    lines = ["---", f"title: {_yaml(title)}", GENERATED, "---", "", f"# {title}", "", intro, "",
             "| Set | Formulas | Description |", "|---|---|---|"]
    sets = [s for s in sets if s.parent is None]  # subsets are on their parent's page
    for formula_set in sets:
        count = f"{len(formula_set)}" + (f" ({len(formula_set.subsets)} subsets)" if formula_set.subsets else "")
        if formula_set.pages:
            count += f" ({len({p.name for f in formula_set if (p := formula_set.page_of(f))})} pages)"
        lines.append(f"| [{_text(formula_set.title)}]({formula_set.name}.md) `{formula_set.name}` "
                     f"| {count} | {_cell(_texts.markdown(formula_set.description))} |")
    lines.append("")
    names = "\n".join(s.name for s in sets)
    lines += ["```{toctree}", ":hidden:", "", names, "```", ""]
    return "\n".join(lines)


#: the folder in `out` that :func:`write` copies figures into (all its own)
FIGURES = "_figures"


def write(out: str | Path, sets: list[FormulaSet], title: str = "Formula sets", guide: str | None = None) -> list[Path]:
    """Write `sets`' pages and the index into the folder `out`, each only
    if it changed (so Sphinx doesn't rebuild what didn't), copy their
    formulas' figures into ``out/_figures``, and remove pages and figures
    this module wrote for sets that are gone

    :returns: the paths written
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = list(sets)
    figures = {}  # destination -> source, relative to `out`
    charts = {}  # destination -> SVG text, relative to `out`
    pages = {}
    files = _files(sets)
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
                                                 files)
        for page in formula_set.pages:
            if any(formula_set.page_of(f) == page for f in formula_set):
                pages[page_file(formula_set, page)] = topic_page(formula_set, page, figure_paths, chart_paths, files)
    pages["index.md"] = index_page(sets, title, guide)
    written = []
    for name, text in pages.items():
        path = out / name
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    files = {name: source.read_bytes() for name, source in figures.items()}
    files.update({name: text.encode("utf-8") for name, text in charts.items()})
    for name, data in files.items():
        path = out / name
        if path.is_file() and path.read_bytes() == data:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        written.append(path)
    for path in out.glob("*.md"):
        if path.name not in pages and _generated(path):
            path.unlink()
    copied = {(out / name).resolve() for name in files}
    if (out / FIGURES).is_dir():
        for path in sorted((out / FIGURES).rglob("*"), reverse=True):  # files before their folders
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
