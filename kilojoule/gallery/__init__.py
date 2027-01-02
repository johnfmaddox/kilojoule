"""The parts a figure is drawn with, each with its picture and its code


The parts of :mod:`kilojoule.figures` (solids, fluids, arrows, labels,
dimensions), the cycle components of :mod:`kilojoule.schemdraw.thermo`,
and a few whole figures to start from. The VS Code extension's Figures view
shows them and inserts the one picked; in any notebook,
``kj.gallery.get("tube")`` shows one to copy::

    kj.gallery.search("arrow")
    kj.gallery.get("tube")

They're in ``parts.toml``, in the order they're listed::

    [tube]
    name = "Tube"
    category = "Solids and fluids"
    description = "A tube cut across, with its fluid inside."
    frame = "canvas"                  # what it's drawn on (FRAMES)
    size = [3, 3]                     # the canvas's, in drawing units
    around = "..."                    # what else is in the picture
    code = 'fs.tube(ax, ${1:(1.5, 1.5)}, ${2:2})$0'

``code`` is the part, with the stops a snippet has
(:mod:`kilojoule.snippets`). It goes in a figure that's already started.
:meth:`Part.whole` is a cell that draws the picture. In both, ``fs`` is
``kj.figures``.
"""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from textwrap import indent
from collections.abc import Iterable

from ..snippets._syntax import escape, stops, text_of  # noqa: F401 (stops: for the parts' tests)

CATEGORIES = ("Whole figures", "Solids and fluids", "Arrows", "Labels and dimensions", "Cycle components")
#: what a part is drawn on -> the line that starts it
FRAMES = {
    "canvas": "fig, ax = fs.canvas({}, {})",
    "drawing": "with fs.drawing() as d:",
    "none": "",  # its code is the whole figure
}
#: a name a part's code uses -> the line that makes it
IMPORTS = {
    "plt": "import matplotlib.pyplot as plt",
    "np": "import numpy as np",
    "Circle": "from matplotlib.patches import Circle",
    "thermo": "from kilojoule.schemdraw import thermo",
    "piston": "from kilojoule.schemdraw.thermo import piston",
}
_FOLDER = Path(__file__).parent
#: each one's picture, made by tools/build_gallery.py
_PICTURES = _FOLDER / "pictures"


@dataclass(frozen=True)
class Drawn:
    """What a notebook already has that a part's code uses

    :param names: the names of ``IMPORTS`` it has imported
    :param kilojoule: its name for kiloJoule, or ``None``
    :param figures: its name for ``kj.figures``, or ``None``
    :param styled: whether it calls ``use_style()``
    """

    names: frozenset = frozenset()
    kilojoule: str | None = None
    figures: str | None = None
    styled: bool = False


@dataclass(frozen=True)
class Part:
    """A part to draw a figure with: its name, its picture and the code
    that draws it

    ``kj.gallery.get()`` gives one, and a cell that ends with it shows
    it::

        part = kj.gallery.get("tube")
        part.name, part.category    # ('Tube', 'Solids and fluids')
        part.text                   # 'fs.tube(ax, (1.5, 1.5), 2.2, wall=0.2, inside="water")'
        part                        # its picture, and a cell to copy that draws it

    :param id: its ID
    :param name: its name, as people write it
    :param category: the kind of part it is
    :param description: what it's for
    :param code: the code that draws it, with a place to fill in for each
        value
    :param frame: what its code needs first: ``"canvas"``, for the parts
        drawn on axes, or the name of another start
    :param size: the size of the canvas its picture is drawn on
    :param around: code its picture is drawn with that isn't part of it
    """

    id: str
    name: str
    category: str
    description: str
    code: str
    frame: str = "canvas"
    size: tuple = ()
    around: str = ""

    @property
    def text(self) -> str:
        """The part's code, filled in as it is in its picture"""
        return text_of(self.code)

    @property
    def picture(self) -> Path:
        """The file of its picture, a PNG"""
        return _PICTURES / f"{self.id}.png"

    def whole(self, have: Drawn = Drawn()) -> str:
        """A cell that draws the picture, as a snippet, less what the
        notebook has"""
        start = [] if have.figures else ["fs = kj.figures"]
        if not have.styled:
            start.append("fs.use_style()")
        frame = FRAMES[self.frame].format(*self.size)
        body = "\n".join(part for part in (escape(self.around), self.code) if part)
        if self.frame == "drawing":
            body = indent(body, "    ")
        figure = "\n".join(part for part in (frame, body) if part)
        return _with_imports("\n\n".join(part for part in ("\n".join(start), figure) if part), have, "fs", "\n\n")

    def alone(self, have: Drawn = Drawn()) -> str:
        """Its code for a figure that's already started, as a snippet, with
        the imports the notebook doesn't have"""
        if self.frame == "none":
            return self.whole(have)
        return _with_imports(self.code, have, "kj.figures", "\n")

    def markdown(self) -> str:
        """The part as Markdown: what it is, and its code to copy::

            part = kj.gallery.get("tube")
            print(part.markdown())      # its name, category and ID, what it's for, and a cell that draws it

        :returns: the Markdown text
        """
        return "\n".join([f"**{self.name}** · {self.category} · `{self.id}`", "", self.description, "",
                          "```python", text_of(self.whole()), "```"]) + "\n"

    def _repr_mimebundle_(self, include=None, exclude=None):
        import base64

        data = base64.b64encode(self.picture.read_bytes()).decode("ascii")
        picture = f'<img src="data:image/png;base64,{data}" alt="{self.name}" style="background: white; max-width: 480px">'
        return {"text/markdown": f"{self.markdown()}\n{picture}\n", "text/plain": repr(self)}


class PartList(tuple):
    """Parts found, shown as a table"""

    @property
    def ids(self) -> list[str]:
        return [p.id for p in self]

    def _repr_markdown_(self):
        rows = [f"| `{p.id}` | {p.name} | {p.category} | {p.description} |" for p in self]
        return "\n".join(["| ID | | | |", "|---|---|---|---|", *rows]) + "\n"


def _with_imports(code, have, figures, between):
    """`code` in the notebook's own names for ``kj`` and ``fs`` (else
    `figures`), after the imports it needs and the notebook doesn't have"""
    code = re.sub(r"(?<![\w.])fs(?=\.)", have.figures or figures, code)
    used = text_of(code)
    lines = [line for name, line in IMPORTS.items()
             if name not in have.names and re.search(rf"(?<![\w.]){name}\b", used)]
    if have.kilojoule:
        code = re.sub(r"(?<![\w.])kj(?=\.)", have.kilojoule, code)
    elif re.search(r"(?<![\w.])kj\.", used):
        lines.insert(0, "import kilojoule as kj")
    return between.join(part for part in ("\n".join(lines), code) if part)


@cache
def load() -> PartList:
    """Every part, in the gallery's order"""
    data = tomllib.loads((_FOLDER / "parts.toml").read_text(encoding="utf-8"))
    parts = []
    for id, fields in data.items():
        for name in ("code", "around"):
            if name in fields:
                fields[name] = fields[name].strip("\n")
        parts.append(Part(id=id, **{**fields, "size": tuple(fields.get("size", ()))}))
    return PartList(sorted(parts, key=lambda p: CATEGORIES.index(p.category)))


def search(text: str = "") -> PartList:
    """Find parts by words::

        kj.gallery.search("arrow")              # a table: each part's ID, name, category and what it's for
        kj.gallery.search("heat arrow").ids     # ['schematic', 'heat_arrow', 'heat_flux']: those with both words
        kj.gallery.search()                     # every part

    :param text: the words to look for, in a part's name, category,
        description or code (default: every part)
    :returns: the parts found, shown as a table
    """
    words = text.casefold().split()
    return PartList(p for p in load() if all(
        w in f"{p.id} {p.name} {p.category} {p.description} {p.text}".casefold() for w in words))


def get(id: str) -> Part:
    """A part, by its ID::

        kj.gallery.get("tube")          # as a cell's last line: the tube's picture, and a cell that draws it
        kj.gallery.get("tube").text     # 'fs.tube(ax, (1.5, 1.5), 2.2, wall=0.2, inside="water")'

    :param id: the part's ID, such as ``"tube"``
    :returns: the part, which a cell that ends with it shows with its code
    :raises KeyError: if there's none; the message has the nearest
    """
    import difflib

    every = {p.id: p for p in load()}
    if id in every:
        return every[id]
    near = difflib.get_close_matches(str(id), every, n=1)
    raise KeyError(f"there's no part {id!r}" + (f"; did you mean {near[0]!r}?" if near else ""))


def ids() -> list[str]:
    """Every part's ID::

        kj.gallery.ids()        # ['schematic', 'cycle', 'plot', 'network', 'metal', 'masonry', ...]

    :returns: the IDs, in the gallery's order
    """
    return load().ids


def read(trees: Iterable[ast.AST]) -> Drawn:
    """What a notebook has, from its cells' syntax trees (:class:`Drawn`)"""
    lines = {line: name for name, line in IMPORTS.items()}
    names, kilojoule, figures, styled = set(), None, None, False
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for name in node.names:
                    one = ast.Import([name]) if isinstance(node, ast.Import) else ast.ImportFrom(node.module, [name], node.level)
                    names.add(lines.get(ast.unparse(one)))
                    if isinstance(node, ast.Import):
                        if name.name == "kilojoule":
                            kilojoule = name.asname or "kilojoule"
                        elif name.name == "kilojoule.figures" and name.asname:
                            figures = name.asname
                    elif (node.module, name.name) == ("kilojoule", "figures"):
                        figures = name.asname or "figures"
                    elif (node.module, name.name) == ("matplotlib", "pyplot") and name.asname == "plt":
                        names.add("plt")
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
                target, value = node.targets[0], node.value
                if value.attr == "figures" and isinstance(value.value, ast.Name) and isinstance(target, ast.Name) \
                        and value.value.id == kilojoule:
                    figures = target.id
            elif isinstance(node, ast.Call):
                called = node.func
                styled = styled or getattr(called, "attr", getattr(called, "id", None)) == "use_style"
    return Drawn(frozenset(names - {None}), kilojoule, figures, styled)
