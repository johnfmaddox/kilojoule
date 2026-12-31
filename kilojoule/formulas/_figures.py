"""Figures and schematics of formulas

A formula file lists its figures, each an image file next to it, most
often to show what its geometric symbols measure::

    [[figures]]
    file = "figures/cylinder_crossflow.svg"
    caption = "A cylinder of diameter D in a cross flow of velocity V"
    symbols = ["Re_D", "Nubar_D"]   # what it shows: the symbol table says so

``formula.figures`` shows them in a notebook (a cell's last line), and
the formula itself, shown, puts them under its general form. They are
for working out a solution, so ``%%kilojoule`` never shows them. A search
result's ``.figures`` shows those of the formulas it lists, and the docs
pages have them in each formula's section.
"""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass, field as _field
from pathlib import Path
from collections.abc import Callable, Collection
from typing import Any

from . import _texts

#: file suffix -> the MIME type it's shown as
FORMATS = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
FIELDS = ("file", "caption", "alt", "credit", "symbols")
#: a thumbnail's height in a search result's table, in pixels (a height,
#: so wide and tall figures make rows of one height)
THUMBNAIL_HEIGHT = 72
#: the folder, beside a figure, of small copies for those tables
THUMBNAILS = "thumbnails"
_TEXT_FIELDS = FIELDS[:4]


class FigureError(ValueError):
    """A figure entry that isn't valid (reported as a FormulaError)"""


@dataclass(frozen=True)
class Figure:
    """An image of a formula: its file, as written and found, and the
    words that go with it"""

    #: the file as the formula file gives it, relative to that file
    file: str
    #: where it is
    path: Path
    #: what it shows, under it
    caption: str = ""
    #: what it shows, for someone who can't see it (default: the caption)
    alt: str = ""
    #: who drew it, or where it's from
    credit: str = ""
    #: the set that added it with ``extends`` ("" for the formula's own)
    added_by: str = ""
    #: the formula's symbols and options it shows, or whose length it
    #: shows (``Re_D`` for a figure of the diameter D)
    symbols: tuple = ()
    #: the formula whose figure it is, where it came from one: its caption's symbols are the formula's
    formula: Any = _field(default=None, compare=False, repr=False)

    @property
    def mimetype(self) -> str:
        return FORMATS[self.path.suffix.lower()]

    @property
    def text(self) -> str:
        """A text stand-in for it: its alt text, caption or file name"""
        return self.alt or self.caption or self.file

    def caption_markdown(self, number: int | None = None) -> str:
        """``*Figure 1.* A cylinder in cross flow. (Drawn for kiloJoule.)``"""
        parts = []
        if number is not None:
            parts.append(f"*Figure {number}.*")
        if self.caption:
            read = _texts.escaped if self.formula is None else self.formula._text_markdown
            parts.append(read(self.caption.rstrip(".") + "."))
        if self.credit:
            parts.append(_texts.escaped(f"({self.credit})"))
        if self.added_by:
            parts.append(_texts.escaped(f"[added by {self.added_by}]"))
        return " ".join(parts)

    @property
    def thumbnail_path(self) -> Path:
        """The file a thumbnail of it holds: ``thumbnails/<its name>.png``
        in its folder, a small copy of it, if there is one, and otherwise
        the figure itself. A detailed figure with a small copy keeps a
        table of search results light."""
        small = self.path.parent / THUMBNAILS / (self.path.stem + ".png")
        return small if small.is_file() else self.path

    def thumbnail(self, height: int = THUMBNAIL_HEIGHT) -> str:
        """It as a small inline image, an HTML ``<img>`` holding its data
        (:attr:`thumbnail_path`'s), for a table cell in a notebook's
        Markdown; its caption shows on hover"""
        source = self.thumbnail_path
        data = base64.b64encode(source.read_bytes()).decode("ascii")
        alt = html.escape(self.text, quote=True).replace("|", "&#124;")
        title = html.escape(self.caption or self.text, quote=True).replace("|", "&#124;")
        # a table squeezes an image to fit its column unless told not to
        return (f'<img src="data:{FORMATS[source.suffix.lower()]};base64,{data}" height="{height}" '
                f'style="height: {height}px; width: auto; max-width: none" alt="{alt}" title="{title}">')

    def _repr_mimebundle_(self, include=None, exclude=None):
        raw = self.path.read_bytes()
        data = raw.decode("utf-8") if self.mimetype == "image/svg+xml" else base64.b64encode(raw).decode("ascii")
        return {self.mimetype: data, "text/plain": repr(self)}

    def _ipython_display_(self):
        Figures([self])._ipython_display_()

    def __repr__(self):
        return f"<Figure {self.file}" + (f": {self.caption}" if self.caption else "") + ">"


class Figures(tuple):
    """Figures, shown one after another with their captions, numbered as
    a formula's symbol table refers to them; ``labels`` head each one
    instead (a search result's figures say which formulas use them)"""

    def __new__(cls, figures=(), labels=()):
        made = super().__new__(cls, figures)
        made.labels = tuple(labels)
        return made

    def numbers(self, name: str) -> list[int]:
        """The numbers of the figures that show the symbol or option `name`"""
        return [number for number, figure in enumerate(self, 1) if name in figure.symbols]

    def _ipython_display_(self):
        from IPython.display import Markdown, display

        if not self:
            display(Markdown("*No figures.*"))
            return
        for number, figure in enumerate(self, 1):
            if number <= len(self.labels) and self.labels[number - 1]:
                display(Markdown(self.labels[number - 1]))
            display(figure._repr_mimebundle_(), raw=True)
            caption = figure.caption_markdown(None if self.labels else number)
            if caption:
                display(Markdown(caption))

    def markdown(self) -> str:
        """Each figure as a line of text (a Markdown string can't hold the
        images): its number, caption and file"""
        return "\n".join(f"- {f.caption_markdown(i)} `{f.file}`" for i, f in enumerate(self, 1))

    def __repr__(self):
        if not self:
            return "<no figures>"
        return "\n".join(f"Figure {i}. {f.text} ({f.file})" for i, f in enumerate(self, 1))


def parse(entries: Collection[dict[str, Any]], base: str | Path, where: str, inside: str | Path | None = None,
          added_by: str = "") -> tuple[Figure, ...]:
    """`entries` (a list of tables, as ``[[figures]]`` gives) as Figures,
    each file found relative to the folder `base`

    :param inside: a folder every file must be in (a set's own folder)
    :raises FigureError: if an entry or its file isn't valid
    """
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, (list, tuple)):
        raise FigureError(f"{where}: figures is a list of tables, [[figures]] with file = \"...\"")
    found = []
    for number, entry in enumerate(entries, 1):
        if isinstance(entry, Figure):
            found.append(entry)
            continue
        if isinstance(entry, str):
            entry = {"file": entry}
        label = f"{where}: figure {number}"
        if not isinstance(entry, dict):
            raise FigureError(f"{label} is a table with file = \"...\"")
        extra = set(entry) - set(FIELDS)
        if extra:
            from ._formula import unknown_fields

            raise FigureError(f"{label} has {', '.join(sorted(extra))}; a figure takes {', '.join(FIELDS)}"
                              + unknown_fields(extra))
        for name in _TEXT_FIELDS:
            if not isinstance(entry.get(name, ""), str):
                raise FigureError(f"{label}: {name} is a string")
        symbols = entry.get("symbols", [])
        if isinstance(symbols, str):
            symbols = [symbols]
        if not isinstance(symbols, (list, tuple)) or not all(isinstance(n, str) for n in symbols):
            raise FigureError(f"{label}: symbols is a list of the formula's symbols and options it shows")
        file = entry.get("file", "").strip()
        if not file:
            raise FigureError(f"{label} needs file, the image's path relative to the formula file")
        path = (Path(base) / file).resolve()
        if path.suffix.lower() not in FORMATS:
            raise FigureError(f"{label}: {file} isn't one of the formats shown "
                              f"({', '.join(sorted(FORMATS))})")
        if inside is not None and not path.is_relative_to(Path(inside).resolve()):
            raise FigureError(f"{label}: {file} is outside the set's folder; put it in the set "
                              "(a figures folder next to the formula files)")
        if not path.is_file():
            raise FigureError(f"{label}: there's no file {file} (looked for {path})")
        found.append(Figure(file, path, entry.get("caption", "").strip(), entry.get("alt", "").strip(),
                            entry.get("credit", "").strip(), added_by, tuple(symbols)))
    return tuple(found)


def field(figure: Figure) -> dict[str, Any]:
    """A figure as a formula file writes it"""
    entry = {"file": figure.file}
    for name in _TEXT_FIELDS[1:]:
        if getattr(figure, name):
            entry[name] = getattr(figure, name)
    if figure.symbols:
        entry["symbols"] = list(figure.symbols)
    return entry


def unknown_symbols(figures: Figures | tuple[Figure, ...], names: set[str]) -> list:
    """``(number, name)`` for each symbol a figure says it shows that
    isn't in `names`"""
    return [(number, name) for number, figure in enumerate(figures, 1)
            for name in figure.symbols if name not in names]


def reference(numbers: list[int], link: Callable | None = None) -> str:
    """``(Figure 1)``, ``(Figures 1, 2)``; each a link when `link`
    (number -> address) is given"""
    if not numbers:
        return ""
    if len(numbers) == 1:
        text = f"Figure {numbers[0]}"
        return f"([{text}]({link(numbers[0])}))" if link else f"({text})"
    shown = [f"[{n}]({link(n)})" if link else str(n) for n in numbers]
    return f"(Figures {', '.join(shown)})"
