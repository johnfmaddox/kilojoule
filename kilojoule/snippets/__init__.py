"""Code to start from

A snippet is a cell that works, such as a plot with labeled axes or a
cycle on a T-s diagram, to fill in with your own names. The VS Code
extension lists them with what each gives and inserts them; in any
notebook, ``kj.snippets.get("line_plot")`` shows one to copy::

    kj.snippets.search("plot")
    kj.snippets.get("line_plot")

Each is a TOML file::

    name = "Line plot"
    category = "Plots"
    order = 1                         # its place in the category
    description = "One quantity against another, with labeled axes."
    imports = ["numpy", "matplotlib"]
    preset = "heat transfer"          # kj.setup()'s, for the example
    before = '''
    x = Quantity(np.linspace(0, 60, 121), 'mm')
    '''
    code = '''
    fig, ax = plt.subplots()
    ax.plot(${1:x}.to('${2:mm}').magnitude, …)$0
    '''

``code`` is the snippet, with VS Code's stops (``${1:x}``), and ``before``
is example data it runs with as it stands. kiloJoule's are in
``snippets/library``. Yours go in a ``snippets`` folder beside a
``kilojoule.toml``, in the notebook's folder or one above it, or beside
your own settings file; one with the same file name as another replaces
it. A picture (``.svg``, ``.png``) or Markdown file with the same name,
beside it, is shown as what it gives.
"""

from __future__ import annotations

import re
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Collection

from .. import _magic
from ._syntax import escape, stops, text_of  # noqa: F401 (stops: for a snippet's tests)

#: what a snippet's ``imports`` can name -> the line, and the name it makes
IMPORTS = {
    "kilojoule": ("import kilojoule as kj", "kj"),
    "numpy": ("import numpy as np", "np"),
    "matplotlib": ("import matplotlib.pyplot as plt", "plt"),
    "pandas": ("import pandas as pd", "pd"),
}
CATEGORIES = ("Plots", "Diagrams", "Tables", "Solving", "Fluid flow", "Dynamics", "Design", "Data")
_FIELDS = {"name", "category", "order", "description", "imports", "preset", "before", "code"}
_LIBRARY = Path(__file__).parent / "library"
#: what each of kiloJoule's gives, made by tools/build_snippet_outputs.py
_OUTPUTS = Path(__file__).parent / "outputs"


class SnippetError(ValueError):
    """A snippet file that can't be used"""


class SnippetFileWarning(UserWarning):
    """A snippet file that was left out"""


@dataclass(frozen=True)
class Snippet:
    """Code to start from: its name, what it's for, its code and what it
    gives

    ``kj.snippets.get()`` gives one, and a cell that ends with it shows
    it::

        snippet = kj.snippets.get("line_plot")
        snippet.name, snippet.category      # ('Line plot', 'Plots')
        print(snippet.text)                 # its code: five lines that plot T_fin against x
        print(snippet.before)               # the data its example uses: two lines that make x and T_fin
        snippet                             # what it's for, its imports, its code and that data, to copy

    :param id: its ID
    :param name: its name, as people write it
    :param code: the code, with a place to fill in for each value
    :param category: the kind of snippet it is
    :param description: what it's for
    :param imports: the import lines it needs
    :param preset: the ``kj.setup()`` preset it's written for
    :param before: code its example needs first, which isn't part of it
    :param order: its place in its category's list
    :param path: the file it comes from
    """

    id: str
    name: str
    code: str
    category: str = "Other"
    description: str = ""
    imports: tuple = ()
    preset: str = "heat transfer"
    before: str = ""
    order: int = 100
    path: Path = field(default=None, compare=False)

    @property
    def text(self) -> str:
        """The snippet's code, filled in as its example is"""
        return text_of(self.code)

    @property
    def magic(self) -> bool:
        """Whether it's a ``%%kilojoule`` cell (or ``%%kj``)"""
        return _magic.is_cell(self.code)

    @property
    def own(self) -> bool:
        """Whether it's the course's or the user's, not kiloJoule's"""
        return self.path is not None and self.path.parent != _LIBRARY

    def import_lines(self, have: Collection[str] = (), example: bool = True) -> list[str]:
        """The import lines it needs, with its example data or without,
        less those for the names in `have`"""
        code = f"{self.before}\n{self.text}" if example else self.text
        return [line for line, name in map(IMPORTS.get, self.imports)
                if name not in have and re.search(rf"\b{name}\b", code)]

    def cells(self, have: Collection[str] = (), example: bool = True) -> list[str]:
        """The cells that run it, as snippets: its imports (less those of
        `have`) and example data, then its code. The imports go in the
        code's own cell when there's no other and it isn't ``%%kilojoule``."""
        imports = "\n".join(self.import_lines(have, example))
        first = escape("\n\n".join(part for part in (imports, self.before if example else "") if part))
        if first and (self.magic or (example and self.before)):
            return [first, self.code]
        return [f"{first}\n\n{self.code}" if first else self.code]

    @property
    def output(self) -> tuple[str, Path]:
        """``(MIME type, path)`` of what the example gives: a picture or
        Markdown, or ``None``"""
        if self.path is None:
            return None
        beside = self.path if self.own else _OUTPUTS / self.path.name
        for suffix, kind in ((".svg", "image/svg+xml"), (".png", "image/png"), (".md", "text/markdown")):
            if beside.with_suffix(suffix).is_file():
                return kind, beside.with_suffix(suffix)
        return None

    def markdown(self) -> str:
        """The snippet as Markdown: what it's for, and its code to copy::

            snippet = kj.snippets.get("line_plot")
            print(snippet.markdown())       # its name, category and ID, what it's for, its imports,
                                            # its code, and the data to try it with

        :returns: the Markdown text
        """
        lines = [f"**{self.name}** · {self.category} · `{self.id}`", "", self.description, ""]
        if self.imports:
            lines += ["```python", *self.import_lines(), "```", ""]
        lines += ["```python", self.text, "```"]
        if self.before:
            lines += ["", "To try it, run this first:", "", "```python", self.before, "```"]
        return "\n".join(lines) + "\n"

    def _repr_markdown_(self):
        return self.markdown()


class SnippetList(tuple):
    """Snippets found, shown as a table"""

    @property
    def ids(self) -> list[str]:
        return [s.id for s in self]

    def _repr_markdown_(self):
        rows = [f"| `{s.id}` | {s.name} | {s.category} | {s.description} |" for s in self]
        return "\n".join(["| ID | | | |", "|---|---|---|---|", *rows]) + "\n"


def read(path: str | Path) -> Snippet:
    """The :class:`Snippet` in a file

    :raises SnippetError: saying what's wrong with it
    """
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SnippetError(f"{path.name}: {error}") from None
    unknown = sorted(set(data) - _FIELDS)
    if unknown:
        raise SnippetError(f"{path.name}: it has {', '.join(unknown)}; a snippet has {', '.join(sorted(_FIELDS))}")
    for name in ("name", "code"):
        if not str(data.get(name, "")).strip():
            raise SnippetError(f"{path.name}: it needs {'a name' if name == 'name' else 'code'}")
    imports = data.pop("imports", [])
    wrong = [n for n in imports if n not in IMPORTS] if isinstance(imports, list) else [imports]
    if wrong:
        raise SnippetError(f"{path.name}: imports takes a list of {', '.join(IMPORTS)}, not {wrong[0]!r}; "
                           "write any other import in the code")
    order = data.pop("order", 100)
    if not isinstance(order, int):
        raise SnippetError(f"{path.name}: order takes a whole number, its place in the category")
    texts = {name: value.strip("\n") if name in ("code", "before") else value for name, value in data.items()}
    if not all(isinstance(value, str) for value in texts.values()):
        raise SnippetError(f"{path.name}: everything but imports and order is text")
    if "kj." in texts["code"] + texts.get("before", "") and "kilojoule" not in imports:
        imports = ["kilojoule", *imports]
    return Snippet(id=path.stem, imports=tuple(imports), order=order, path=path, **texts)


def folders(start: Path | None = None) -> list[Path]:
    """The folders snippets are found in, kiloJoule's first; one in a
    later folder replaces an earlier one with its ID"""
    from .._params import CONFIG_FILE, config_dir

    folder = Path(start or Path.cwd()).resolve()
    above = [d / "snippets" for d in reversed((folder, *folder.parents)) if (d / CONFIG_FILE).is_file()]
    found = [_LIBRARY, config_dir() / "snippets", *above]
    return [f for i, f in enumerate(found) if f.is_dir() and f not in found[:i]]


def load(start: Path | None = None) -> SnippetList:
    """Every snippet for a notebook in the folder `start` (default: the
    working folder), by category; a file that can't be used is left out
    with a warning"""
    found = {}
    for folder in folders(start):
        for path in sorted(folder.glob("*.toml")):
            try:
                found[path.stem] = read(path)
            except SnippetError as error:
                warnings.warn(f"{folder}: {error}", SnippetFileWarning, stacklevel=2)
    order = {name: i for i, name in enumerate(CATEGORIES)}
    return SnippetList(sorted(found.values(), key=lambda s: (order.get(s.category, len(order)), s.category, s.order, s.name)))


def search(text: str = "") -> SnippetList:
    """Find snippets by words::

        kj.snippets.search("plot")              # a table: each snippet's ID, name, category and what it's for
        kj.snippets.search("error bars").ids    # ['data_and_model']: the one with both words
        kj.snippets.search()                    # every snippet

    :param text: the words to look for, in a snippet's name, category,
        description or code (default: every snippet)
    :returns: the snippets found, shown as a table
    """
    words = text.casefold().split()
    return SnippetList(s for s in load() if all(
        w in f"{s.id} {s.name} {s.category} {s.description} {s.text}".casefold() for w in words))


def get(id: str) -> Snippet:
    """A snippet, by its ID::

        kj.snippets.get("line_plot")                # as a cell's last line: what it's for, and its code to copy
        print(kj.snippets.get("line_plot").text)    # the code alone, five lines

    :param id: the snippet's ID, such as ``"line_plot"``
    :returns: the snippet, which a cell that ends with it shows with its
        code
    :raises KeyError: if there's none; the message has the nearest
    """
    import difflib

    every = {s.id: s for s in load()}
    if id in every:
        return every[id]
    near = difflib.get_close_matches(str(id), every, n=1)
    raise KeyError(f"there's no snippet {id!r}" + (f"; did you mean {near[0]!r}?" if near else ""))


def ids() -> list[str]:
    """Every snippet's ID::

        kj.snippets.ids()       # ['line_plot', 'compare_curves', 'data_and_model', 'parametric_study', ...]

    :returns: the IDs, by category
    """
    return load().ids
