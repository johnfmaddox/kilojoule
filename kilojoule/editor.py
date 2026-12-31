"""What an editor asks kiloJoule

The VS Code extension runs ``python -m kilojoule.editor`` with the
notebook's Python and talks to it a line at a time: each request is a
line of JSON, ``{"id": 1, "method": "formulas.find", "params": {...}}``,
and so is its answer, ``{"id": 1, "result": ...}`` or ``{"id": 1,
"error": "..."}``. So the extension shows the formulas of the kiloJoule
the notebook uses, with the course's own among them, and holds no copy
of its own.

It reads a notebook's cells to see how the notebook imports kiloJoule and
what its ``setup()`` line says. It never runs them.

The JupyterLab extension asks the notebook's own kernel instead, over a
comm named ``kilojoule.editor`` (:func:`listen`), with the same requests as
its messages. There kiloJoule is as the notebook set it up, and nothing
here changes that: no ``setup()``, no change of folder.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import warnings
from collections.abc import Callable, Collection, Iterable
from typing import Any, TYPE_CHECKING

from . import _magic
from .snippets._syntax import escape as _escape
from .snippets._syntax import text_of as snippet_text

if TYPE_CHECKING:
    from .formulas._formula import Formula

#: raised when a change to the methods breaks an older extension
PROTOCOL = 1
#: the comm's name, in a notebook's kernel
COMM = "kilojoule.editor"
#: the command lines an editor may start beside a notebook's kernel (``run``):
#: a module and, for the ``kilojoule`` command, the first word after it
RUNNABLE = ("kilojoule homework", "kilojoule course")

METHODS = {}


def _method(name):
    def add(function):
        METHODS[name] = function
        return function

    return add


class Session:
    """What the server remembers between requests: the notebook it's
    answering for"""

    def __init__(self, live: bool = False) -> None:
        #: in the notebook's own kernel: what it set up is what's shown
        self.live = live
        self.folder = None
        self.setup = None
        self.stamp = None  # in a kernel: what the notebook had set up at the last answer
        self.runs = {}  # the command lines started for it, by number
        self.files = ()  # its settings files, and when each last changed
        self.prefix = "kj.formulas"
        self.messages = []


@_method("hello")
def _hello(session):
    import kilojoule

    return {"protocol": PROTOCOL, "version": kilojoule.__version__, "python": sys.executable,
            "folder": os.path.dirname(kilojoule.__file__),
            "runs": sys.platform != "emscripten"}  # whether this Python can start another (``run``): not in a browser


# ------------------------------------------------------------ the notebook


def _parsed(cells, unfinished=False):
    """The syntax tree of each code cell that can be read, its magics left
    out

    :param unfinished: also each line that can be read alone of a cell that
        can't be, such as one with a ``with`` block still to be filled in
    """
    for text in cells:
        text = "\n".join("" if line.lstrip().startswith(("%", "!")) else line for line in text.splitlines())
        try:
            yield ast.parse(text)
        except (SyntaxError, ValueError):
            if unfinished:
                yield from _parsed(line.strip() for line in text.splitlines())


def read_imports(cells: Collection[str]) -> tuple[set[str], str | None]:
    """What a notebook's cells import of what snippets need: the names
    they use that are already there (``np``, ``plt``), ``kj`` among them if
    it has kiloJoule under any name, and that name, or ``None``"""
    from .snippets import IMPORTS

    lines = {line: name for line, name in IMPORTS.values()}
    have, kilojoule_name = set(), None
    for tree in _parsed(cells, unfinished=True):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    if name.name == "kilojoule":
                        kilojoule_name = name.asname or "kilojoule"
                        have.add("kj")
                    else:
                        have.add(lines.get(ast.unparse(ast.Import([name]))))
            elif isinstance(node, ast.ImportFrom) and node.module == "matplotlib":
                have.update("plt" for name in node.names if name.name == "pyplot" and name.asname == "plt")
    return have - {None}, kilojoule_name


def read_cells(cells: list[str]) -> tuple[str | None, tuple[tuple, dict] | None]:
    """How a notebook reaches the formula library, and its ``setup()``
    call's arguments, from its code cells' text

    :param cells: the text of each code cell
    :return: ``(prefix, setup)``: ``"kj.formulas"``, ``"formulas"`` or the
        like, or ``None`` if nothing imports kiloJoule; and ``(args,
        kwargs)`` of the last ``setup()`` call whose arguments are all
        written out, or ``None``
    """
    return _read_cells(cells)[:2]


def _read_cells(cells):
    """:func:`read_cells`, and where that call is: ``(cell, node)``, the
    cell by its number, or ``None``"""
    prefix = setup = at = None
    modules, functions = set(), set()  # what kilojoule and its setup() are called
    for number, node in ((n, node) for n, text in enumerate(cells) for tree in _parsed([text]) for node in ast.walk(tree)):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "kilojoule":
                    modules.add(name.asname or "kilojoule")
                    prefix = f"{name.asname or 'kilojoule'}.formulas"
        elif isinstance(node, ast.ImportFrom) and node.module == "kilojoule" and not node.level:
            for name in node.names:
                if name.name in ("*", "setup"):
                    functions.add(name.asname or "setup")
                if name.name in ("*", "formulas") and prefix is None:
                    prefix = name.asname or "formulas"
        elif isinstance(node, ast.Call) and _is_setup(node.func, modules, functions):
            try:
                setup = (tuple(ast.literal_eval(a) for a in node.args),
                         {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg})
            except ValueError:  # worked out when the notebook runs
                continue
            at = (number, node)
    return prefix, setup, at


def _is_setup(function, modules, functions):
    if isinstance(function, ast.Name):
        return function.id in functions
    return (isinstance(function, ast.Attribute) and function.attr == "setup"
            and isinstance(function.value, ast.Name) and function.value.id in modules)


@_method("context")
def _context(session, folder=None, cells=()):
    """Answer for the notebook in `folder` with these code cells: with
    its course's formulas, and its ``setup()``'s textbook and names"""
    import kilojoule
    from kilojoule.formulas._sets import library

    prefix, setup = read_cells(cells)
    if session.live:
        return _live_context(session, prefix, setup)
    changed = False
    messages = []
    if folder and folder != session.folder and os.path.isdir(folder):
        os.chdir(folder)
        session.folder = folder
        session.setup = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            library.reload()
        messages += [str(w.message) for w in caught]
        changed = True
    files = _settings_files(folder or session.folder)
    if changed or setup != session.setup or files != session.files:
        args, kwargs = setup or (("heat transfer",), {})  # the default settings: no textbook
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                kilojoule.setup(*args, **{**kwargs, "quiet": True})
            except Exception as error:  # what the notebook's own cell will say when it runs
                messages.append(f"setup(): {error}")
        messages += [str(w.message) for w in caught]
        session.setup, session.files = setup, files
        changed = True
    if (prefix or "kj.formulas") != session.prefix:
        session.prefix = prefix or "kj.formulas"
        changed = True
    if changed:
        session.messages = messages
    return {"changed": changed, "prefix": session.prefix, "imported": prefix is not None,
            "messages": session.messages}


def _live_context(session, prefix, setup):
    """The same answer in the notebook's kernel, where ``setup()`` has run
    or will: nothing is set up, reloaded or moved. ``changed`` says the
    notebook has changed what the formulas show since the last answer.
    The kernel's folder and the ``setup()`` line as written are kept, for
    the settings that apply (``settings.show``)."""
    from kilojoule import params
    from kilojoule.formulas._sets import library

    now = (os.getcwd(), repr(params["formulas.textbooks"]), sum(len(s.formulas) for s in library.sets().values()))
    changed = now != session.stamp or (prefix or "kj.formulas") != session.prefix
    session.stamp, session.prefix = now, prefix or "kj.formulas"
    session.folder, session.setup = now[0], setup
    session.messages = []  # the notebook's own setup() said what there was to say
    return {"changed": changed, "prefix": session.prefix, "imported": prefix is not None,
            "messages": session.messages}


def _settings_files(folder):
    """The settings files a notebook in `folder` reads, each with its time"""
    from ._params import definition_files

    found = []
    for path in definition_files(folder):
        try:
            found.append((path, path.stat().st_mtime_ns))
        except OSError:  # gone since
            pass
    return tuple(found)


# ------------------------------------------------------------ formulas


@_method("formulas.find")
def _find(session, text="", applies_to=None, given=()):
    """The formulas the words, choices and values find, and what's left
    to narrow by: :class:`kilojoule.formulas._browse.Browse`'s answers

    :param given: ``[{"name": "Re_D", "value": "2e4", "units": ""}, …]``
    """
    from kilojoule.formulas._browse import Browse, _value_code
    from kilojoule.units import Quantity

    state = Browse(text, prefix=session.prefix)
    messages = []
    for key, value in (applies_to or {}).items():
        try:
            state.choose(key, value or None)
        except ValueError as error:  # a choice of another notebook's formula sets
            messages.append(str(error))
    for item in given:
        name, units = item["name"], (item.get("units") or "").strip()
        try:
            number = float(item["value"])
            state.give(name, Quantity(number, units) if units else number)
            state.found  # a value in the wrong units raises here
        except Exception as error:
            state.give(name, None)
            messages.append(str(error))
    found = state.found
    return {
        "total": len(state._everything),
        "formulas": [{"id": f.qualified_id, "name": f.name, "kind": f.kind, "set": f.set,
                      "description": f.description, "source": f.source if f.citations else ""} for f in found],
        "choices": [{"key": key, "any": state.without(key) if key in state.applies_to else len(found),
                     "chosen": state.applies_to.get(key, ""), "values": pairs}
                    for key, pairs in state.choices().items()],
        "ranges": [{"name": n, "units": state.units_of(n)} for n in state.ranges()],
        "given": [{"name": n, "text": f"{n} = {_value_code(v)}"} for n, v in state.given.items()],
        "code": state.code(),
        "messages": messages,
    }


@_method("formulas.show")
def _show(session, id):
    """Everything about a formula, as Markdown (its display math in
    ``$$``), with its figures as data an ``<img>`` shows"""
    import base64

    from kilojoule import formulas
    from kilojoule.assignments._markdown import _display_math

    f = formulas.get(id)
    head, tail = f._markdown_parts()
    tail = tail.replace(" · `.template()` gives a call to paste", "").replace(
        "`.template()` gives a call to paste", "")
    figures = [{"src": f"data:{g.mimetype};base64,{base64.b64encode(g.path.read_bytes()).decode('ascii')}",
                "alt": g.text, "caption": g.caption_markdown(n)} for n, g in enumerate(f.figures, start=1)]
    return {
        "id": f.qualified_id,
        "name": f.name,
        "head": _display_math(head),
        "figures": figures,
        "tail": _display_math(tail),
        "docs": f.docs_url,
        "links": {r.docs_url: r.qualified_id for r in f.related() if r.docs_url},
        "computes": bool(f.computes),
        "targets": list(f.equation_symbols) if f.computes else [],
        "output": f.output,
        "options": [{"name": n, "choices": list(c)} for n, c in f.options.items()],
    }


@_method("formulas.call")
def _call(session, id, target=None, options=None, comments=True, magic=False):
    """A call to insert, as text and as a VS Code snippet: Tab goes from
    one argument to the next, each filled in with its symbol's own name"""
    from kilojoule import formulas

    f = formulas.get(id)
    chosen = {k: v for k, v in (options or {}).items() if v}
    snippet = call_snippet(f, target=target or None, prefix=session.prefix, options=chosen, comments=comments)
    if magic:
        snippet = f"{_magic.CELL}\n" + snippet
    return {"snippet": snippet, "text": snippet_text(snippet)}


@_method("formulas.python")
def _python(session, id, target=None, options=None):
    """The formula as Python that runs without kiloJoule"""
    from kilojoule import formulas

    f = formulas.get(id)
    return {"text": str(f.code(target or None, **{k: v for k, v in (options or {}).items() if v}))}


def call_snippet(formula: Formula, target: str | None = None, prefix: str = "kj.formulas",
                 options: dict[str, str] | None = None, comments: bool = True) -> str:
    """:meth:`~kilojoule.formulas.Formula.template` as a VS Code snippet

    The first stop is the name it assigns, then each argument, filled in
    with its symbol's name (``T_inf=T_inf``). An option that isn't chosen
    is a list to pick from, starting at ``...``, which kiloJoule won't run
    with, so none is chosen by accident.

    :param comments: a line for each argument, saying what it is; without
        them, the call on one line and the optional arguments left out
    """
    from .formulas._code import call_parts, shown_line

    if not formula.computes:    # only shown: the line that shows it, in a %%kilojoule cell
        return _escape(shown_line(formula, prefix)) + "$0"
    call = call_parts(formula, target=target, prefix=prefix, options=options)
    stop = iter(range(1, 1000))
    assigns = f"${{{next(stop)}:{_escape(call.target)}}} = {_escape(call.function)}("
    first = [f'"{call.finds}"'] if call.finds else []

    def value(a):
        if a.value is not None:
            return _escape(a.value)
        if a.choices:
            items = ",".join(_escape(c, ",|") for c in ["...", *(f'"{c}"' for c in a.choices)])
            return f"${{{next(stop)}|{items}|}}"
        return f"${{{next(stop)}:{_escape(a.name)}}}"

    if not comments:
        given = [f"{a.name}={value(a)}" for a in call.arguments if not a.optional]
        return assigns + ", ".join(first + given) + ")$0"

    def shown(a):
        return a.text() if a.optional or a.value is not None else f"{a.name}={'...' if a.choices else a.name},"

    width = max((len(shown(a)) for a in call.arguments), default=0)
    lines = [*map(_escape, call.comments), assigns, *(f"    {f}," for f in first)]
    for a in call.arguments:
        code = _escape(shown(a)) if a.optional else f"{a.name}={value(a)},"
        lines.append(f"    {code}{' ' * (width - len(shown(a)))}  # {_escape(a.comment)}")
    return "\n".join([*lines, ")$0"])


# ------------------------------------------------------------ snippets


@_method("snippets.find")
def _find_snippets(session, text=""):
    """The snippets with the words of `text` in them: kiloJoule's, the
    course's and the user's own"""
    from kilojoule import snippets

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        everything = snippets.load()
        found = snippets.search(text)
    return {"total": len(everything), "messages": list(dict.fromkeys(str(w.message) for w in caught)),
            "snippets": [{"id": s.id, "name": s.name, "category": s.category, "own": s.own} for s in found]}


@_method("snippets.show")
def _show_snippet(session, id):
    """A snippet, as Markdown, and what its example gives: a picture as
    data an ``<img>`` shows, or Markdown"""
    from kilojoule import snippets
    from kilojoule.assignments._markdown import _display_math

    s = snippets.get(id)
    tail = "".join(f"\n\n{title}\n\n```python\n{code}\n```" for title, code in (
        ("Its example data:", s.before), ("It needs:", "\n".join(s.import_lines({"kj"})))) if code)
    if s.preset != "heat transfer":
        tail += f"\n\nIt's for a notebook set up with `kj.setup('{s.preset}')`."
    if s.own:
        tail += f"\n\nFrom `{s.path}`."
    picture = markdown = None
    if s.output:
        kind, path = s.output
        if kind == "text/markdown":
            markdown = _display_math(path.read_text(encoding="utf-8"))
        else:
            picture = _picture(path)
    return {"id": s.id, "name": s.name, "category": s.category, "head": f"## {s.name}\n\n{s.description}",
            "code": f"```python\n{s.text}\n```", "tail": tail.strip(), "picture": picture, "output": markdown,
            "example": bool(s.before)}


@_method("snippets.insert")
def _insert_snippet(session, id, cells=(), example=False, cursor=False):
    """The cells to insert, each as text and as a VS Code snippet: with
    the imports the notebook's `cells` don't have, and in the name it
    gives kiloJoule

    :param example: its example data first
    :param cursor: for a cell that has code in it: one piece, without a
        ``%%kilojoule`` line
    """
    from kilojoule import snippets

    s = snippets.get(id)
    have, kilojoule_name = read_imports(cells)
    made = s.cells(have, example=example)
    if cursor:
        made = ["\n\n".join(_magic.body(cell) for cell in made)]
    if kilojoule_name and kilojoule_name != "kj":
        made = [re.sub(r"\bkj\.", f"{kilojoule_name}.", cell) for cell in made]
    return {"cells": [{"snippet": cell, "text": snippet_text(cell)} for cell in made]}


# ------------------------------------------------------------ figures


@_method("figures.find")
def _find_figures(session, text=""):
    """The gallery's parts with the words of `text` in them, each with its
    picture (all of them together are about 100 kB)"""
    from kilojoule import gallery

    return {"total": len(gallery.ids()), "messages": [], "figures": [
        {"id": p.id, "name": p.name, "category": p.category, "picture": _picture(p.picture)} for p in gallery.search(text)]}


@_method("figures.show")
def _show_figure(session, id):
    """A part, as Markdown, its picture, and whether it's a whole figure"""
    from kilojoule import gallery

    p = gallery.get(id)
    return {"id": p.id, "name": p.name, "category": p.category, "head": f"## {p.name}\n\n{p.description}",
            "code": f"```python\n{p.text}\n```", "picture": _picture(p.picture), "whole": p.frame == "none"}


@_method("figures.insert")
def _insert_figure(session, id, cells=(), whole=True):
    """The code to insert, as text and as a VS Code snippet, in the names
    the notebook's `cells` use and with the imports they don't have

    :param whole: a figure that draws the part's picture, or the part
        alone, for a figure that's already started
    """
    from kilojoule import gallery

    part, have = gallery.get(id), gallery.read(_parsed(cells, unfinished=True))
    code = part.whole(have) if whole else part.alone(have)
    return {"cells": [{"snippet": code, "text": snippet_text(code)}]}


def _picture(path):
    """A picture as data an ``<img>`` shows"""
    import base64

    kind = "image/svg+xml" if path.suffix == ".svg" else "image/png"
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


# ------------------------------------------------------------ properties


@_method("properties.find")
def _find_properties(session, text="", kind=""):
    """The substances and materials with the words of `text` in a name,
    formula or category, of one `kind` if it's named; at most
    :data:`kilojoule._property_finder.LIMIT` of them, the best first.
    ``kinds`` counts what the words find of each kind."""
    from kilojoule import _property_finder as finder

    found = finder.find(text, kind)
    return {"total": len(finder.items()), "messages": [],
            "kinds": [{"id": id, "name": name, "count": count} for id, name, count in finder.kinds(text)],
            "properties": [{"id": item.id, "name": item.name, "kind": finder.KINDS[item.kind], "detail": item.detail}
                           for item in found[:finder.LIMIT]]}


@_method("properties.show")
def _show_properties(session, id):
    """What's known of one: its heading and what follows as Markdown, the
    models its properties come from, and, for each, what fixes a state"""
    from kilojoule import _property_finder as finder

    item = finder.get(id)
    head, tail = finder.about(item, _kilojoule_name(session))
    shown = {"id": item.id, "name": item.name, "kind": finder.KINDS[item.kind], "head": head, "tail": tail,
             "models": [{"id": model, "name": finder._MODELS[model][0]} for model in item.models],
             "forms": {model: finder.form(model) for model in item.models}}
    if item.kind == finder.calculator.KIND:  # a calculator: the form's words say what it does
        shown["labels"] = dict(finder.calculator.LABELS)
    return shown


@_method("properties.state")
def _state(session, id, model=None, given=()):
    """Its properties at a state (:func:`kilojoule._property_finder.state`)"""
    from kilojoule import _property_finder as finder

    return finder.state(finder.get(id), model or None, given)


@_method("properties.code")
def _property_code(session, id, model=None, what="load", given=(), find=None, magic=False, cells=()):
    """The code to insert, as text and as a VS Code snippet: the line that
    loads its properties, or a property looked up at the state `given`"""
    from kilojoule import _property_finder as finder

    _, name = read_imports(cells)
    snippet = finder.code(finder.get(id), model or None, name or _kilojoule_name(session), what, given, find or None, magic)
    return {"snippet": snippet, "text": snippet_text(snippet)}


# ------------------------------------------------------------ plots


@_method("plots.find")
def _find_plots(session, text=""):
    """The plots with the words of `text` in them: a fluid's diagrams, a
    property against temperature, and the snippets that plot"""
    from kilojoule import _plot_finder as plots

    return {"total": len(plots.items()), "messages": [], "plots": [
        {"id": p.id, "name": p.name, "category": p.category, "description": p.description} for p in plots.find(text)]}


@_method("plots.show")
def _show_plot(session, id):
    """A plot: what it's for as Markdown, and what to type before it's
    drawn (``fields``). One of the snippets' is shown as its snippet is,
    with its picture and code; another is drawn in the view (``draws``)."""
    from kilojoule import _plot_finder as plots

    plot = plots.get(id)
    if plot.snippet is not None:
        return {**_show_snippet(session, plot.snippet.id), "id": plot.id, "fields": [], "draws": False}
    try:
        tail = "### In a notebook\n\n```python\n" + snippet_text(plots.code(plot, None, _kilojoule_name(session))) + "\n```"
    except Exception:  # what it starts with isn't to be had here
        tail = ""
    return {"id": plot.id, "name": plot.name, "category": plot.category, "head": f"## {plot.name}\n\n{plot.description}",
            "code": "", "tail": tail, "picture": None, "output": None, "example": False, "draws": True,
            "fields": [{"name": f.name, "label": f.label, "value": f.value, "hint": f.hint, "choices": list(f.choices)}
                       for f in plot.fields]}


@_method("plots.draw")
def _draw_plot(session, id, values=None):
    """A plot drawn from what's typed: ``picture``, data an ``<img>``
    shows, and ``message`` (:func:`kilojoule._plot_finder.draw`). In a
    notebook's kernel, the states it names are marked from its table."""
    from kilojoule import _plot_finder as plots

    return plots.draw(plots.get(id), values, live=session.live)


@_method("plots.code")
def _plot_code(session, id, values=None, cells=(), example=False, cursor=False):
    """The cells to insert, each as text and as a VS Code snippet, in the
    notebook's own name for kiloJoule and with the imports and the
    properties its `cells` don't have"""
    from kilojoule import _plot_finder as plots

    plot = plots.get(id)
    if plot.snippet is not None:
        return _insert_snippet(session, plot.snippet.id, cells, example, cursor)
    have, name = read_imports(cells)
    made = plots.code(plot, values, name or _kilojoule_name(session), cells, have)
    return {"cells": [{"snippet": made, "text": snippet_text(made)}]}


def _kilojoule_name(session):
    """What the notebook calls kiloJoule"""
    return session.prefix.removesuffix(".formulas") if session.prefix.endswith(".formulas") else "kj"


# ------------------------------------------------------------ homework


@_method("homework.show")
def _homework(session, path, handwork=None, format=None):
    """What was done with a notebook (:func:`kilojoule.homework.status`)"""
    from kilojoule import homework

    return homework.status(path, handwork=handwork or None, format=format or None)


@_method("course.show")
def _course(session, folder):
    """How a course folder stands (:func:`kilojoule.course.status`)"""
    from kilojoule import course

    return course.status(folder)


@_method("homework.made")
def _made(session, folder):
    """The ``Submission`` folder in `folder`, where what's turned in is
    put: ``made``, its path; ``when`` it was last written (milliseconds
    since 1970; 0 for never); and ``first``, a file in it"""
    from pathlib import Path

    made = Path(folder) / "Submission"
    try:
        names = sorted(f.name for f in made.iterdir())
        when = made.stat().st_mtime * 1000
    except OSError:
        return {"made": str(made), "when": 0, "first": ""}
    return {"made": str(made), "when": when, "first": names[0] if names else ""}


# ------------------------------------------------------------ beside a kernel
# What an editor with no files or programs of its own asks of a notebook's
# kernel: JupyterLab's extension, which runs in a browser.


@_method("notebook.place")
def _place(session, path):
    """Where this Python finds the notebook JupyterLab calls `path`, which
    is counted from the folder JupyterLab shows: its ``path`` and
    ``folder`` here, and ``root``, that folder JupyterLab shows (``None``
    if the notebook isn't in one by those names)

    :raises FileNotFoundError: if it isn't in the kernel's folder, nor
        where the kernel was started for it
    """
    from pathlib import Path, PurePosixPath

    served = PurePosixPath(path)
    folders = dict.fromkeys(f for f in (os.getcwd(), os.path.dirname(os.environ.get("JPY_SESSION_NAME", ""))) if f)
    file = next((Path(f, served.name) for f in folders if Path(f, served.name).is_file()), None)
    if file is None:
        raise FileNotFoundError(f"{served.name} isn't in its kernel's folder, {os.getcwd()}. "
                                "Save the notebook, or restart its kernel.")
    file = file.absolute()
    above = len(served.parts)
    same = [os.path.normcase(a) == os.path.normcase(b) for a, b in zip(file.parts[-above:], served.parts)]
    root = file.parents[above - 1] if len(file.parts) > above and all(same) else None
    return {"path": str(file), "folder": str(file.parent), "root": str(root) if root else None}


@_method("files.there")
def _there(session, paths):
    """Whether each of `paths` is there"""
    return {"there": [os.path.exists(path) for path in paths]}


class _Run:
    """A command line running beside the kernel, and what it has written
    since it was last read. A thread reads it, so the kernel goes on
    answering and running cells."""

    def __init__(self, module, args, cwd):
        import codecs
        import subprocess
        import threading

        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        if env.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
            del env["MPLBACKEND"]  # the kernel's own: it draws in a notebook
        self.process = subprocess.Popen(
            [sys.executable, "-P", "-m", module, *args], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.stopped = False
        self._decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        self._lock = threading.Lock()
        self._text = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        for chunk in iter(lambda: self.process.stdout.read1(4096), b""):
            with self._lock:
                self._text.append(self._decode(chunk))

    def read(self):
        """What it wrote since the last call, and whether it's over"""
        done = self.process.poll() is not None and not self._reader.is_alive()
        with self._lock:
            text, self._text = "".join(self._text), []
        return {"text": text.replace("\r\n", "\n"), "done": done,
                "code": None if self.stopped or not done else self.process.returncode}

    def stop(self):
        self.stopped = True
        if self.process.poll() is None:
            self.process.terminate()


@_method("run")
def _run(session, module, args=(), cwd=None):
    """Start one of kiloJoule's command lines (`RUNNABLE`) with this
    Python, as ``python -P -m module args`` in the folder `cwd`
    (``python -P -m kilojoule homework check ...``), and answer at once
    with its ``id``. ``run.read`` gives what it writes."""
    args = [str(a) for a in args]
    line = " ".join([module, *args[:1]])
    if line not in RUNNABLE:
        raise ValueError(f"{line} isn't a command line an editor starts: {', '.join(RUNNABLE)}")
    if sys.platform == "emscripten":
        raise OSError("A browser's Python can't start another. Use JupyterLab on a computer for this.")
    number = max(session.runs, default=0) + 1
    session.runs[number] = _Run(module, args, cwd)
    return {"id": number}


@_method("run.read")
def _read_run(session, id):
    """What a command line has written since it was last read: ``text``;
    ``done``, whether it's over; and its exit ``code`` (``None`` while it
    runs, and if it was stopped). One that's over is forgotten once read."""
    told = session.runs[id].read()
    if told["done"]:
        del session.runs[id]
    return told


@_method("run.stop")
def _stop_run(session, id):
    """End a command line that's running"""
    if id in session.runs:
        session.runs[id].stop()
    return {}


# ------------------------------------------------------------ the instructor's


def _build_status(status):
    return {"name": status.name, "path": str(status.path), "state": status.state, "why": status.why, "when": status.when,
            "warnings": status.warnings, "version": status.version,
            "files": {name: str(path) for name, path in status.files.items()},
            "problems": [_build_status(s) for s in status.problems],
            "versions": [_build_status(s) for s in status.versions]}


@_method("build.show")
def _builds(session, path):
    """How the builds of what a file belongs to stand: ``problem``, for a
    notebook in a problem folder, and ``assignments``, those that list it
    or the file itself (:mod:`kilojoule.assignments._record`). ``varied``
    is whether the problem can have other versions, and ``folder`` the
    problem folder a notebook alone in its folder would make, built"""
    from pathlib import Path

    from kilojoule.course import _check as _course_check
    from kilojoule.assignments import _record, assignment_status, find_problem, in_layout, problem_status
    from kilojoule.problems import _vary

    path = Path(path)
    if path.suffix.lower() == ".md":
        listed = _course_check.kind(path.read_text(encoding="utf-8")) == "assignment"
        return {"problem": None, "varied": False, "folder": None, "assignments": [_build_status(assignment_status(path))] if listed else []}
    try:
        problem = find_problem(path)
        if problem.folder.parent.name == "Versions":
            problem = find_problem(problem.folder.parent.parent)
    except ValueError:
        return {"problem": None, "varied": False, "folder": None, "assignments": []}
    try:
        varied = _vary.has_varied_givens(problem.folder)
    except ValueError:
        varied = True  # it has some, with a mistake: making a version says what it is
    assignments = [_build_status(assignment_status(a)) for a in _record.assignments_of(problem)]
    ready = in_layout(problem.notebook)
    try:
        alone = not ready and find_problem(problem.folder).notebook == problem.notebook
    except ValueError:
        alone = False  # among other notebooks
    return {"problem": _build_status(problem_status(problem.folder)) if ready else None, "varied": varied,
            "folder": str(problem.folder) if alone else None, "assignments": assignments}


@_method("course.files")
def _course_files(session, folder):
    """The course files in and around a folder"""
    from kilojoule.course._build import find_course_files

    return {"files": [str(f) for f in find_course_files(folder)]}


@_method("course.builds")
def _course_builds(session, path):
    """How the build of each thing a course file publishes stands"""
    from kilojoule.course._build import course_builds

    return {"items": [{**_build_status(status), "assignment": item.assignment, "path": str(item.path),
                       "folder": item.entry.folder} for item, status in course_builds(path)]}


@_method("course.publishing")
def _course_publishing(session, path, on=None):
    """What publishing a course file would do now, and how its clone
    stands (:func:`kilojoule.course._build.course_status`)"""
    import datetime

    from kilojoule import settings
    from kilojoule.course._build import course_status

    status = course_status(path, on=datetime.date.fromisoformat(on) if on else None)
    result, clone, course = status["publish"], status["clone"], status["course"]

    def name(entry):
        return entry.folder if entry.title == "." else entry.title.removesuffix(".md").removesuffix("-Rubric")

    places = settings.places(path)
    return {
        "title": course.title, "repo": course.repo, "clone": {**vars(clone), "folder": str(clone.folder)},
        "added": result.added, "updated": result.updated, "removed": result.removed,
        "kept": [f"{name}: {why}" for name, why in result.kept.items()], "warnings": result.warnings,
        "coming": [{"date": date.isoformat(), "what": what, "folder": entry.folder,
                    "name": name(entry),
                    "line": places.get((*entry.at, what if what == "solutions" else "release"), places.get(entry.at, 0))}
                   for date, what, entry in status["coming"]],
    }


# ------------------------------------------------------------ grading


@_method("grading.files")
def _grading_files(session, folder):
    """The grading folders' files in and around a folder"""
    from kilojoule.grading._folder import find_gradings

    return {"files": [str(f) for f in find_gradings(folder)]}


@_method("grading.new")
def _new_grading(session, assignment, folder, students=None):
    """Start a grading folder (:func:`kilojoule.grading.new_grading`)"""
    from kilojoule.grading import new_grading

    return {"path": str(new_grading(assignment, folder, students))}


@_method("grading.show")
def _show_grading(session, path):
    """What a ``grading.toml`` grades and how each step stands
    (:func:`kilojoule.grading.status`), by group"""
    from pathlib import Path

    from kilojoule import settings
    from kilojoule.grading import GradingError, read_grading, status
    from kilojoule.grading._status import GROUPS, in_repository

    path = Path(path)
    findings = settings.check(path)
    repository = in_repository(path.parent)
    found = {"path": str(path), "folder": str(path.parent), "name": path.parent.name, "assignment": None, "numbered": False,
             "findings": [_finding(f) for f in findings], "groups": [],
             "repository": str(repository) if repository else None, "unnamed": [], "names": []}
    try:
        grading = read_grading(path)
        steps = status(grading)
    except GradingError as error:
        if not any(f.severity == "error" for f in findings):
            found["findings"].append({"message": str(error), "severity": "error", "start": [0, 0], "end": [0, 0]})
        return found
    try:
        used = {n.casefold() for n in grading.copies.values()}
        found["unnamed"] = [c for c, n in grading.copies.items() if not n]
        found["names"] = [n for n in grading.class_list if n.casefold() not in used] if grading.numbered else []
    except (ValueError, OSError):
        pass  # the names' step says what's wrong
    found.update(name=grading.name, assignment=str(grading.assignment), numbered=grading.numbered, groups=[
        {"id": id, "label": label, "steps": [
            {**vars(s), "covers": [str(p) for p in s.covers], "open": [str(p) for p in s.open]}
            for s in steps if s.group == id]} for id, label in GROUPS.items()])
    return found


@_method("grading.name")
def _name_copy(session, path, copy, name):
    """Write the name on a numbered copy's cover in the covers list"""
    from kilojoule.grading import read_grading

    read_grading(path).name_copy(copy, name)
    return {}


# ------------------------------------------------------------ settings


@_method("settings.show")
def _settings(session, folder=None):
    """The settings files that apply to the notebook in use, or to
    `folder`, what the notebook's ``setup()`` made of them, and the
    settings to pick a value for (``settings.put`` writes it)"""
    from kilojoule import settings
    from kilojoule._params import CONFIG_FILE, config_dir

    folder = folder or session.folder
    notebook, options = None, []
    if session.setup is not None:
        args, kwargs = session.setup
        name = kwargs.get("profile")
        found = [f for f in settings.files(folder) if any(s.path == ("profiles", name) for s in f.sections)]
        section = next((s for f in found for s in f.sections if s.path == ("profiles", name)), None)
        notebook = {
            "preset": args[0] if args else kwargs.get("preset"),
            "profile": name,
            "at": {"file": str(found[0].path), "line": section.line} if section else None,
            "applied": [{"key": a.key, "value": a.value, "doc": a.doc, "source": a.source,
                         "at": {"file": a.at[0], "line": a.at[1]} if a.at else None}
                        for a in settings.applied(args, kwargs)],
        }
        options = settings.options(args, kwargs)
    return {
        "notebook": notebook,
        "options": options,
        "own": str(config_dir() / CONFIG_FILE),
        "files": [{"path": str(f.path), "own": f.own,
                   "sections": [{"name": s.name, "path": list(s.path), "text": s.text, "line": s.line,
                                 "applies": s.applies} for s in f.sections],
                   "findings": [_finding(x) for x in f.findings]} for f in settings.files(folder)],
    }


@_method("settings.put")
def _put_setting(session, cells, key, value=None):
    """Write a setting into the notebook's ``setup()`` call, or take it
    out if `value` is ``None``: the number of the cell the call is in,
    and that cell's new text. Nothing changes until the cell runs"""
    from kilojoule import params
    from kilojoule.settings import _setup_call

    section, _, name = key.partition(".")
    if section not in _setup_call.SECTIONS or key not in params._parameters:
        raise ValueError(f"setup() takes no {key!r}")
    if value is not None:
        params._checked(key, params._parameters[key].check, value)
    _, setup, at = _read_cells(cells)
    if at is None:
        raise ValueError("The notebook has no setup() line with its settings written out: change this one where they're worked out.")
    number, call = at
    text = _setup_call.put(cells[number], call, key, value)
    # read again: the setting is the one thing that changed
    (args, kwargs), now = setup, _read_cells([*cells[:number], text, *cells[number + 1:]])[1]
    wanted = {**(kwargs.get(section) or {}), name: value}
    if value is None:
        wanted.pop(name, None)
    if now is None or now[0] != args or {**now[1], section: now[1].get(section) or {}} != {**kwargs, section: wanted}:
        raise ValueError("The setup() line is written in a way this can't change: change it in the cell.")
    return {"cell": number, "text": text}


def _finding(finding):
    return {"message": finding.message, "severity": finding.severity,
            "start": list(finding.start), "end": list(finding.end)}


@_method("settings.check")
def _check_settings(session, path, text):
    """What's wrong with a settings file as it's written
    (:func:`kilojoule.settings.check`)"""
    from kilojoule import settings

    return {"findings": [_finding(f) for f in settings.check(path, text)]}


@_method("settings.complete")
def _complete_settings(session, path, text, line, column):
    """What can go at the cursor (:func:`kilojoule.settings.complete`)"""
    from kilojoule import settings

    return {"items": settings.complete(path, text, line, column)}


@_method("settings.hover")
def _hover_settings(session, path, text, line, column):
    """What's at the cursor (:func:`kilojoule.settings.hover`)"""
    from kilojoule import settings

    return settings.hover(path, text, line, column)


@_method("settings.template")
def _settings_template(session, own=False):
    """A new settings file's text (:func:`kilojoule.settings.template`)"""
    from kilojoule import settings

    return {"text": settings.template(own)}


@_method("settings.make")
def _make_settings(session, path, own=False):
    """Write a new settings file at `path`, never over one that's there;
    ``made`` says whether it was written"""
    from pathlib import Path

    from kilojoule import settings
    from kilojoule._params import CONFIG_FILE

    file = Path(path)
    if file.name != CONFIG_FILE:
        raise ValueError(f"a settings file is named {CONFIG_FILE}")
    file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(file, "x", encoding="utf-8") as out:
            out.write(settings.template(own))
    except FileExistsError:
        return {"made": False}
    return {"made": True}


# ------------------------------------------------------------ the server


def answer(session: Session, line: str) -> dict[str, Any]:
    """The answer to a line: a dict to write as JSON"""
    try:
        request = json.loads(line)
    except ValueError as error:
        return {"id": None, "error": f"{error}", "type": type(error).__name__}
    return respond(session, request)


def respond(session: Session, request: dict[str, Any]) -> dict[str, Any]:
    """The answer to a request, ``{"id": 1, "method": ..., "params": {...}}``"""
    try:
        method = METHODS.get(request["method"])
        if method is None:
            raise ValueError(f"this kiloJoule has no {request['method']!r}; "
                             "a newer one may (or the extension is older than it)")
        return {"id": request.get("id"), "result": method(session, **request.get("params", {}))}
    except Exception as error:
        number = request.get("id") if isinstance(request, dict) else None
        return {"id": number, "error": f"{error}" or type(error).__name__, "type": type(error).__name__}


def listen() -> None:
    """Answer an editor from this kernel, over comms named `COMM`: each
    message a request, as :func:`respond` takes it, and each answer a
    message back. Calling it again changes nothing. The JupyterLab
    extension runs it in the notebook's kernel before it opens its comm."""
    from comm import get_comm_manager

    get_comm_manager().register_target(COMM, _opened)


def _opened(comm, message):
    session = Session(live=True)

    @comm.on_msg
    def received(message):
        with warnings.catch_warnings():  # nothing of it belongs in a cell's output
            warnings.simplefilter("ignore")
            reply = respond(session, message["content"]["data"])
        comm.send(json.loads(json.dumps(reply)))


def serve(lines: Iterable[str], write: Callable) -> None:
    """Answer each of `lines` with `write`, until they end"""
    session = Session()
    for line in lines:
        if line.strip():
            write(json.dumps(answer(session, line)) + "\n")


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr  # nothing a library prints gets in among the answers

    def write(text):
        out.write(text)
        out.flush()

    serve(iter(sys.stdin.readline, ""), write)
    return 0


if __name__ == "__main__":
    sys.exit(main())
