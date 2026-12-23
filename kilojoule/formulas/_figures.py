"""Figures and schematics of formulas (roadmap feature 15)

A formula file lists its figures, each an image file next to it, most
often to show what its geometric symbols measure::

    [[figures]]
    file = "figures/cylinder_crossflow.svg"
    caption = "A cylinder of diameter D in a cross flow of velocity V"

``formula.figures`` shows them in a notebook (a cell's last line), and
the formula itself, shown, puts them under its general form. They are
for working out a solution, so ``%%showcalc`` never shows them. A search
result's ``.figures`` shows those of the formulas it lists, and the docs
pages have them in each formula's section.
"""

import base64
from dataclasses import dataclass
from pathlib import Path

#: file suffix -> the MIME type it's shown as
FORMATS = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
FIELDS = ("file", "caption", "alt", "credit")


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

    @property
    def mimetype(self):
        return FORMATS[self.path.suffix.lower()]

    @property
    def text(self):
        """A text stand-in for it: its alt text, caption or file name"""
        return self.alt or self.caption or self.file

    def caption_markdown(self, number=None):
        """``*Figure 1.* A cylinder in cross flow. (Drawn for kiloJoule.)``"""
        from ._formula import _markdown_text

        parts = []
        if number is not None:
            parts.append(f"*Figure {number}.*")
        if self.caption:
            parts.append(_markdown_text(self.caption.rstrip(".") + "."))
        if self.credit:
            parts.append(_markdown_text(f"({self.credit})"))
        if self.added_by:
            parts.append(_markdown_text(f"[added by {self.added_by}]"))
        return " ".join(parts)

    def _repr_mimebundle_(self, include=None, exclude=None):
        raw = self.path.read_bytes()
        data = raw.decode("utf-8") if self.mimetype == "image/svg+xml" else base64.b64encode(raw).decode("ascii")
        return {self.mimetype: data, "text/plain": repr(self)}

    def _ipython_display_(self):
        Figures([self])._ipython_display_()

    def __repr__(self):
        return f"<Figure {self.file}" + (f": {self.caption}" if self.caption else "") + ">"


class Figures(tuple):
    """Figures, shown one after another with their captions; ``labels``
    head each one (a search result's figures say which formulas use them)"""

    def __new__(cls, figures=(), labels=()):
        made = super().__new__(cls, figures)
        made.labels = tuple(labels)
        return made

    def _ipython_display_(self):
        from IPython.display import Markdown, display

        if not self:
            display(Markdown("*No figures.*"))
            return
        for number, figure in enumerate(self, 1):
            if number <= len(self.labels) and self.labels[number - 1]:
                display(Markdown(self.labels[number - 1]))
            display(figure._repr_mimebundle_(), raw=True)
            caption = figure.caption_markdown(number if len(self) > 1 else None)
            if caption:
                display(Markdown(caption))

    def markdown(self):
        """Each figure as a line of text (a Markdown string can't hold the
        images): its number, caption and file"""
        return "\n".join(f"- {f.caption_markdown(i)} `{f.file}`" for i, f in enumerate(self, 1))

    def __repr__(self):
        if not self:
            return "<no figures>"
        return "\n".join(f"Figure {i}. {f.text} ({f.file})" for i, f in enumerate(self, 1))


def parse(entries, base, where, inside=None, added_by=""):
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
            raise FigureError(f"{label} has {', '.join(sorted(extra))}; a figure takes {', '.join(FIELDS)}")
        for name in FIELDS:
            if not isinstance(entry.get(name, ""), str):
                raise FigureError(f"{label}: {name} is a string")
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
                            entry.get("credit", "").strip(), added_by))
    return tuple(found)


def field(figure):
    """A figure as a formula file writes it"""
    entry = {"file": figure.file}
    for name in FIELDS[1:]:
        if getattr(figure, name):
            entry[name] = getattr(figure, name)
    return entry
