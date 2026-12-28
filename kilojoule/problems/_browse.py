"""Browsing the problem banks with widgets::

    kj.problems.browse()
    kj.problems.browse("cylinder", kind="exam")

A search box, a drop-down for each thing that would narrow the list
(bank, kind, topic, each facet the banks list, the courses the problems
were used in, each value with the number of problems it leaves) and a
"not used since" term narrow the banks as :func:`kilojoule.problems.search`
does. Pick a problem to read its statement and details; add problems to
an assignment to get the ``problems:`` lines of an assignment file
(:mod:`kilojoule.assignments`), with their minutes added up. The search
is written out as a line of code too.

Needs ipywidgets (``pip install "kilojoule[widgets]"``). :class:`ProblemBrowse`
does the searching and writes the code, with no widgets, so it's tested
on its own; :class:`ProblemBrowser` puts widgets on it.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .._widgets import INSTALL, _escape, _string, copy_button

if TYPE_CHECKING:
    from ._bank import Problem, ProblemList

#: the keys every problem can be narrowed by, besides its banks' facets
#: (``kind`` and ``topic`` first, ``course``, where it was used, last)
FIXED = ("bank", "kind", "topic")


def _values(problem, key):
    """What `problem` has for drop-down `key`, as a tuple of strings"""
    if key == "bank":
        return (problem.bank.prefix,) if problem.bank else ()
    if key == "kind":
        return tuple(problem.kind)
    if key == "topic":
        return tuple(problem.topics)
    if key == "course":
        return tuple(dict.fromkeys(u.course for u in problem.used if u.course))
    value = problem.applies_to.get(key)
    if value is None:
        return ()
    return tuple(str(v) for v in value) if isinstance(value, (list, tuple)) else (str(value),)


class ProblemBrowse:
    """The state of a problem browser, with no widgets: words, the values
    chosen, and the term problems mustn't have been used since; what
    they find, what's left to narrow by, and the code that finds it again

    :ivar text: the words searched for
    :ivar chosen: key (``kind``, ``topic``, ``bank``, ``course`` or a
        facet) -> the value chosen
    :ivar unused: ``""`` (any), ``"never"`` (never used; ``"ever"``
        too, as on the command line) or a term
        (``fa25``): not used in it or since
    :ivar picked: the IDs added to the assignment, in order
    """

    def __init__(self, text: str = "", unused: str = "", prefix: str = "kj.problems", **conditions: Any) -> None:
        from . import all as every

        self._everything = every()
        self.prefix = prefix
        self.text = str(text)
        self.chosen = {}
        self.unused = ""
        self.picked = []
        for key, value in conditions.items():
            self.choose(key, value)
        self.set_unused(unused)

    # ------------------------------------------------------------ changing

    def keys(self) -> list[str]:
        """Every key a drop-down can narrow by, in order"""
        facets = []
        for problem in self._everything:
            names = list(problem.bank.applies_to) if problem.bank else []
            for name in [*names, *problem.applies_to]:
                if name not in facets:
                    facets.append(name)
        return [*FIXED, *[f for f in facets if f not in FIXED], "course"]

    def choose(self, key: str, value: str | None) -> None:
        """Keep the problems with `value` of `key`; ``None`` takes the
        choice away

        :raises ValueError: for a key or value no problem has
        """
        if value is None:
            self.chosen.pop(key, None)
            return
        keys = self.keys()
        if key not in keys:
            raise ValueError(f"the problems can't be narrowed by {key!r}; they can by " + ", ".join(keys))
        values = {v for p in self._everything for v in _values(p, key)}
        if str(value) not in values:
            raise ValueError(f"{key}={value!r}: no problem has it; they have "
                             + ", ".join(map(repr, sorted(values))))
        self.chosen[key] = str(value)

    def set_unused(self, text: str) -> None:
        """Keep the problems not used in term `text` or since (``fa25``);
        ``"never"``: never used; ``""``: any

        :raises ValueError: for a term that can't be read
        """
        from ._bank import Term

        text = str(text or "").strip()
        never = text.lower() in ("never", "ever")  # the command line's --unused-since ever
        if text and not never:
            Term.parse(text)  # raises for one it can't read
        self.unused = "never" if never else text

    def pick(self, pid: str) -> None:
        """Add problem `pid` to the assignment (once)"""
        if pid and pid not in self.picked:
            self.picked.append(pid)

    def unpick(self, pid: str | None = None) -> None:
        """Take problem `pid` out of the assignment; ``None``: every one"""
        if pid is None:
            self.picked.clear()
        elif pid in self.picked:
            self.picked.remove(pid)

    def clear(self) -> None:
        """Back to every problem (the assignment's kept)"""
        self.text = ""
        self.chosen.clear()
        self.unused = ""

    # ------------------------------------------------------------ finding

    @property
    def found(self) -> ProblemList:
        """The problems found: a :class:`~kilojoule.problems.ProblemList`"""
        return self._found()

    def _found(self, without=None):
        found = self._everything.search(self.text)
        conditions = {k: v for k, v in self.chosen.items() if k != without}
        if conditions:
            found = found.where(**conditions)
        if self.unused == "never":
            found = found.unused()
        elif self.unused:
            found = found.unused(since=self.unused)
        return found

    def choices(self) -> dict[str, list[tuple]]:
        """key -> ``[(value, count), …]`` for each key worth a drop-down:
        one chosen, or one whose values would narrow what's found. A
        key's counts are of what the other choices find, so a choice can
        be changed, not only added to."""
        out = {}
        found = self.found
        for key in self.keys():
            pool = self._found(without=key) if key in self.chosen else found
            counter = Counter(v for p in pool for v in _values(p, key))
            narrows = any(n < len(pool) for n in counter.values())
            if key in self.chosen or (counter and narrows):
                values = sorted(counter, key=lambda v: (-counter[v], v.lower()))
                if key in self.chosen and self.chosen[key] not in counter:
                    values.append(self.chosen[key])
                out[key] = [(v, counter[v]) for v in values]
        return out

    def without(self, key: str) -> int:
        """How many problems there'd be without the choice for `key`"""
        return len(self._found(without=key))

    def code(self) -> str:
        """The line that finds them again:
        ``kj.problems.search("cylinder", kind="exam").unused(since="fa25")``"""
        args = [_string(self.text)] if self.text.strip() else []
        args += [f"{k}={_string(v)}" for k, v in self.chosen.items()]
        code = f"{self.prefix}.search({', '.join(args)})"
        if self.unused == "never":
            code += ".unused()"
        elif self.unused:
            code += f".unused(since={_string(self.unused)})"
        return code

    # ------------------------------------------------------------ using

    def problem(self, pid: str) -> Problem:
        from . import get

        return get(pid)

    def assignment(self, relative_to: Path | None = None) -> str:
        """The ``problems:`` lines of an assignment file for the problems
        picked, each its source notebook relative to `relative_to` (the
        working folder: where the assignment file is going), and their
        minutes added up"""
        if not self.picked:
            return ""
        lines, minutes, unknown = ["problems:"], 0.0, []
        for pid in self.picked:
            problem = self.problem(pid)
            lines.append(f"  - {_path(problem.notebook or problem.folder, relative_to)}"
                         + f"   # {problem.id} {problem.title}")
            if problem.minutes is None:
                unknown.append(problem.id)
            else:
                minutes += problem.minutes
        if len(unknown) == len(self.picked):
            total = "# minutes: none given"
        else:
            total = f"# about {minutes:g} minutes"
            if unknown:
                total += f", not counting {', '.join(unknown)} (no minutes given)"
        return "\n".join([total, *lines])


def _path(path, relative_to=None):
    """`path` relative to `relative_to` (the working folder), with
    forward slashes; absolute when on another drive"""
    try:
        text = os.path.relpath(Path(path), Path(relative_to or os.getcwd()))
    except ValueError:  # another drive
        text = str(path)
    return text.replace("\\", "/")


# figures in a statement point beside its notebook, which a preview
# elsewhere can't show: they're named instead
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
_IMG_TAG = re.compile(r"<img\b[^>]*?src=[\"']([^\"']+)[\"'][^>]*>", re.IGNORECASE)


def statement(problem: Problem) -> str:
    """`problem`'s statement, from its source notebook, as Markdown
    (the title, Given, Find and parts, as the student version keeps
    them), its figures named rather than shown"""
    from ..assignments._student import statement_cells

    path = problem.notebook
    if path is None or not path.exists():
        return ""
    try:
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    except (OSError, ValueError):
        return ""
    parts = []
    for index, why in sorted(statement_cells(cells).items()):
        source = cells[index].get("source", "")
        text = "".join(source) if isinstance(source, list) else str(source)
        if why == "title":  # its heading, not the author's block under it
            text = "\n".join(line for line in text.splitlines() if line.lstrip().startswith("#"))
        text = _IMAGE.sub(lambda m: f"*(figure: {m.group(1) or Path(m.group(2)).name})*", text)
        text = _IMG_TAG.sub(lambda m: f"*(figure: {Path(m.group(1)).name})*", text)
        parts.append(text.strip())
    return "\n\n".join(p for p in parts if p)


def details(problem: Problem) -> str:
    """What the bank says about `problem`, as Markdown"""
    from ._bank import _last_used

    rows = [("Kind", ", ".join(problem.kind)),
            ("Minutes", "" if problem.minutes is None else f"{problem.minutes:g}"),
            ("Topics", ", ".join(problem.topics)),
            ("Facets", "; ".join(problem.facets())),
            ("Formulas", ", ".join(f"`{f}`" for f in problem.formulas)),
            ("Derived from", problem.derived_from or ""),
            ("Last used", _last_used(problem)),
            ("Source", str(problem.provenance) if problem.provenance else ""),
            ("License", problem.license),
            ("Folder", f"`{problem.folder}`")]
    lines = [f"**{problem.id} · {problem.title}**", ""]
    if problem.description:
        lines += [problem.description, ""]
    lines += [f"- **{name}:** {value}" for name, value in rows if value]
    return "\n".join(lines)


class ProblemBrowser:
    """Widgets on a :class:`ProblemBrowse`: shown, a notebook can search
    the problem banks and gather an assignment's problems

    :ivar state: the :class:`ProblemBrowse` the widgets change
    """

    def __init__(self, text: str = "", unused: str = "", prefix: str = "kj.problems", rows: int = 10,
                 relative_to: Path | None = None, **conditions: Any) -> None:
        import ipywidgets as w

        self.state = ProblemBrowse(text, unused=unused, prefix=prefix, **conditions)
        self.prefix = prefix
        self.relative_to = relative_to
        self._busy = False
        self._dropdowns = {}

        full = w.Layout(width="100%")
        grow = w.Layout(flex="1 1 auto", width="auto")
        self.words = w.Text(value=self.state.text, placeholder="words: cylinder, fin, heat exchanger…",
                            description="Search", layout=w.Layout(flex="1 1 auto", width="auto"))
        self.clear = w.Button(description="Clear", layout=w.Layout(width="6em", flex="0 0 auto"))
        self.facets = w.HBox(layout=w.Layout(flex_flow="row wrap"))
        self.unused = w.Text(value=self.state.unused, placeholder="fa25, or never", description="Not used since",
                             continuous_update=False, layout=w.Layout(width="20em"),
                             style={"description_width": "initial"})
        self.message = w.HTML()
        self.count = w.HTML()
        self.results = w.Select(options=[], rows=rows, layout=full)
        self.add = w.Button(description="Add to assignment", layout=w.Layout(width="auto"),
                            tooltip="add the problem picked to the assignment's problems")
        self.remove = w.Button(description="Take it out", layout=w.Layout(width="auto"))
        self.empty = w.Button(description="Empty the assignment", layout=w.Layout(width="auto"))
        self.search_code = w.Textarea(description="Find them", rows=1, layout=grow,
                                      style={"description_width": "6em"})
        self.call_code = w.Textarea(description="Use it", rows=2, layout=grow,
                                    style={"description_width": "6em"})
        self.assignment = w.Textarea(description="Assignment", rows=4, layout=grow,
                                     placeholder="problems added to the assignment",
                                     style={"description_width": "6em"})
        self.copy_search, self.copy_call, self.copy_assignment = w.HTML(), w.HTML(), w.HTML()
        self.detail = w.Output()
        self.table = w.Output()
        self.tabs = w.Tab(children=[self.detail, self.table])
        self.tabs.set_title(0, "Problem")
        self.tabs.set_title(1, "Table")
        self.widget = w.VBox([
            w.HBox([self.words, self.clear], layout=full),
            self.facets,
            self.unused,
            self.message,
            self.count,
            self.results,
            w.HBox([self.add, self.remove, self.empty]),
            w.HBox([self.search_code, self.copy_search], layout=full),
            w.HBox([self.call_code, self.copy_call], layout=full),
            w.HBox([self.assignment, self.copy_assignment], layout=full),
            self.tabs,
        ])

        self.words.observe(self._on_words, names="value")
        self.unused.observe(self._on_unused, names="value")
        self.clear.on_click(self._on_clear)
        self.results.observe(self._on_select, names="value")
        self.add.on_click(self._on_add)
        self.remove.on_click(self._on_remove)
        self.empty.on_click(self._on_empty)
        self.tabs.observe(self._on_tab, names="selected_index")
        self.refresh()

    # ------------------------------------------------------------ results

    @property
    def found(self) -> ProblemList:
        """The problems found"""
        return self.state.found

    @property
    def selected(self) -> Problem:
        """The problem picked in the list, or ``None``"""
        return self.state.problem(self.results.value) if self.results.value else None

    @property
    def code(self) -> str:
        """The line that finds the problems again"""
        return self.state.code()

    # ------------------------------------------------------------ drawing

    def refresh(self) -> None:
        """Redraw everything from the state"""
        import ipywidgets as w

        self._busy = True
        try:
            found = self.state.found
            shown = []
            for key, pairs in self.state.choices().items():
                dropdown = self._dropdowns.get(key)
                if dropdown is None:
                    dropdown = w.Dropdown(description=key, layout=w.Layout(width="auto"),
                                          style={"description_width": "initial"})
                    dropdown.observe(lambda change, key=key: self._on_choice(key, change), names="value")
                    self._dropdowns[key] = dropdown
                every = self.state.without(key) if key in self.state.chosen else len(found)
                dropdown.options = [(f"any ({every})", "")] + [(f"{v} ({n})", v) for v, n in pairs]
                dropdown.value = self.state.chosen.get(key, "")
                shown.append(dropdown)
            self.facets.children = shown
            self.count.value = f"<b>{len(found)} problem{'s' if len(found) != 1 else ''}</b>"
            picked = self.results.value
            ids = found.ids()
            self.results.options = [(self._label(p, ids), p.id) for p in found._rows()]
            self.results.value = picked if picked in ids else (found._rows()[0].id if ids else None)
            self.search_code.value = self.state.code()
            self.copy_search.value = copy_button(self.search_code.value)
            self._show_assignment()
        finally:
            self._busy = False
        self._show_selected()
        if self.tabs.selected_index == 1:
            self._show_table()

    def _label(self, problem, ids):
        variant = "  ↳ " if problem.derived_from in ids else ""
        parts = [f"{variant}{problem.id}  {problem.title}"]
        if problem.kind:
            parts.append(", ".join(problem.kind))
        if problem.minutes is not None:
            parts.append(f"{problem.minutes:g} min")
        if problem.id in self.state.picked:
            parts.append("✓ in the assignment")
        return "  ·  ".join(parts)

    def _show_selected(self):
        from IPython.display import Markdown, display

        problem = self.selected
        self.detail.clear_output()
        if problem is None:
            self.call_code.value = self.copy_call.value = ""
            return
        self.call_code.value = f"problem = {self.prefix}.get({_string(problem.id)})   # {problem.title}"
        self.copy_call.value = copy_button(self.call_code.value)
        text = details(problem)
        found = statement(problem)
        if found:
            text += "\n\n---\n\n" + found
        with self.detail:
            display(Markdown(text))

    def _show_assignment(self):
        self.assignment.value = self.state.assignment(self.relative_to)
        self.assignment.rows = max(2, min(12, self.assignment.value.count("\n") + 1))
        self.copy_assignment.value = copy_button(self.assignment.value)

    def _show_table(self):
        from IPython.display import HTML, display

        self.table.clear_output()
        with self.table:
            display(HTML(self.state.found._repr_html_()))

    # ------------------------------------------------------------ events

    def _on_words(self, change):
        if not self._busy:
            self.state.text = change["new"]
            self.refresh()

    def _on_choice(self, key, change):
        if not self._busy:
            self.state.choose(key, change["new"] or None)
            self.refresh()

    def _on_unused(self, change):
        if self._busy:
            return
        self.message.value = ""
        try:
            self.state.set_unused(change["new"])
        except ValueError as error:
            self.message.value = f"<span style='color:#b03a2e'>{_escape(error)}</span>"
            return
        self.refresh()

    def _on_clear(self, _=None):
        self.state.clear()
        self._busy = True
        self.words.value = self.unused.value = ""
        self._busy = False
        self.message.value = ""
        self.refresh()

    def _on_select(self, change):
        if not self._busy:
            self._show_selected()

    def _on_add(self, _=None):
        self.state.pick(self.results.value)
        self.refresh()

    def _on_remove(self, _=None):
        self.state.unpick(self.results.value)
        self.refresh()

    def _on_empty(self, _=None):
        self.state.unpick()
        self.refresh()

    def _on_tab(self, change):
        if change["new"] == 1:
            self._show_table()

    # ------------------------------------------------------------ showing

    def _repr_mimebundle_(self, include=None, exclude=None):
        # the widgets, and for what can't show them the search as code
        bundle = dict(self.widget._repr_mimebundle_(include=include, exclude=exclude) or {})
        bundle["text/plain"] = repr(self)
        found = len(self.found)
        bundle["text/markdown"] = (f"Problem browser (its widgets show in a live notebook): {found} "
                                   f"problem{'s' if found != 1 else ''}, found by `{self.code}`")
        return bundle

    def __repr__(self):
        found = len(self.found)
        return f"<ProblemBrowser: {found} problem{'s' if found != 1 else ''}; {self.code}>"


def browse(text: str = "", unused: str = "", prefix: str = "kj.problems", relative_to: str | Path | None = None,
           **conditions: Any) -> ProblemList | ProblemBrowser:
    """A problem browser to show in a notebook (:class:`ProblemBrowser`);
    without ipywidgets, a warning saying how to install it and the
    search's table instead"""
    try:
        import ipywidgets  # noqa: F401
    except ImportError:
        import warnings

        from . import search

        warnings.warn(f"browsing problems needs ipywidgets: {INSTALL}. Here is the search instead.",
                      stacklevel=2)
        found = search(text, **conditions)
        if unused:
            never = str(unused).strip().lower() in ("never", "ever")
            found = found.unused() if never else found.unused(since=unused)
        return found
    return ProblemBrowser(text, unused=unused, prefix=prefix, relative_to=relative_to, **conditions)
