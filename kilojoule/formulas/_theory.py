"""Theory pages for formula sets: introductions and concepts

A set's docs teach as well as list. Three kinds of Markdown file, written by
hand, sit beside the formula files, and :mod:`kilojoule.formulas._docs`
builds them into the pages:

- ``<set>/theory/index.md`` is the subject's overview, shown on the set's
  own page;
- ``<set>/theory/<page>.md`` is a topic's introduction (the physics, how to
  choose a formula, a worked example), shown at the top of that page of the
  set's docs, above its formulas;
- ``concepts/<name>.md``, in the folder the sets are in, is a concept with a
  page of its own (the Reynolds number, a boundary layer). A formula links
  to a concept wherever its texts, its symbols or what it applies to name
  it, and the concept's page lists the formulas that do.

Each file reads as it is in Obsidian and on GitHub: it opens with YAML front
matter, may repeat its title as a ``# Heading``, and links other files by
their relative paths (another concept's file, a theory page, a formula's
``.toml`` file, a figure). The build turns each link into one to the page
that file becomes.

A concept's front matter::

    ---
    title: Reynolds number
    summary: The ratio of inertia to viscous forces in a flow.
    group: Dimensionless groups
    symbol: Re
    terms: [Reynolds number]
    applies_to: [regime=laminar, regime=turbulent]
    formulas: [fluids.reynolds_number]
    builds_on: [viscosity]
    walkthrough: reynolds-number
    ---

``terms`` are the words that link to it (its title when left out; a plural
``s`` and a hyphen for a space are matched too), ``applies_to`` the
``key=value`` pairs of a formula's ``applies_to`` that do (``kind=correlation``
for a formula's kind, and ``heat_transfer.mode=convection`` for a key of one
set only), ``formulas`` the formulas that define it, and ``builds_on`` the
concepts to know first. An
introduction's front matter takes ``summary``, ``builds_on`` and
``walkthrough``.

The front matter is read here, with no YAML library: a value is text, a
list in brackets, or a list of ``- item`` lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Iterator

if TYPE_CHECKING:
    from ._sets import FormulaSet, Page

#: the folder of a set's introductions, in the set's folder
THEORY = "theory"
#: the folder of concepts, beside the sets' folders; and of their pages, in the docs
CONCEPTS = "concepts"
#: a set's overview, and the concepts' own first page
INDEX = "index.md"

_CONCEPT_FIELDS = ("title", "summary", "group", "symbol", "terms", "applies_to", "formulas", "builds_on",
                   "walkthrough")
_INTRO_FIELDS = ("title", "summary", "builds_on", "walkthrough")
_INDEX_FIELDS = ("title", "summary", "groups")
_LISTS = ("terms", "applies_to", "formulas", "builds_on", "groups")


class TheoryError(Exception):
    """A theory file that can't be read: its message says what's wrong, and where"""


# ------------------------------------------------------------ front matter

def _scalar(text):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        inner = text[1:-1]
        return inner.replace('\\"', '"') if text[0] == '"' else inner.replace("''", "'")
    return text


def _inline_list(text):
    """The items of ``[a, "b, c", d]``"""
    items, item, quote = [], "", ""
    for character in text.strip()[1:-1]:
        if quote:
            item += character
            if character == quote:
                quote = ""
        elif character in "\"'" and not item.strip():  # a quotation mark opens an item; in one it's an apostrophe
            quote = character
            item += character
        elif character == ",":
            items.append(item)
            item = ""
        else:
            item += character
    if item.strip():
        items.append(item)
    return [_scalar(i) for i in items if i.strip()]


def front_matter(text: str, where: str = "") -> tuple[dict, str]:
    """A Markdown file's front matter, as a dictionary, and the rest of its text

    :param text: the file's text
    :param where: the file's name, for an error's message
    :returns: ``(fields, body)``; no fields for a file with no front matter
    :raises TheoryError: for front matter that doesn't end, or a line that
        is neither ``key: value`` nor an item of a list
    """
    if not text.startswith("---"):
        return {}, text
    lines = text.split("\n")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise TheoryError(f"{where}: the front matter opened on line 1 has no closing ---") from None
    fields, key = {}, None
    for number, line in enumerate(lines[1:end], 2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"\s+-\s+(.*)$|-\s+(.*)$", line)
        if item and key is not None and isinstance(fields[key], list):
            fields[key].append(_scalar(item.group(1) or item.group(2)))
            continue
        pair = re.match(r"([A-Za-z_][\w-]*):(?:\s+(.*))?$", line)
        if not pair:
            raise TheoryError(f"{where}: line {number} of the front matter is neither `key: value` nor a list's item")
        key, value = pair.group(1), (pair.group(2) or "").strip()
        if not value:
            fields[key] = []
        elif value.startswith("[") and value.endswith("]"):
            fields[key] = _inline_list(value)
        else:
            fields[key] = _scalar(value)
    return fields, "\n".join(lines[end + 1:])


def _fields(text, where, allowed):
    fields, body = front_matter(text, where)
    extra = sorted(set(fields) - set(allowed))
    if extra:
        raise TheoryError(f"{where}: the front matter has {', '.join(extra)}; it takes {', '.join(allowed)}")
    for name in _LISTS:
        if name in fields and not isinstance(fields[name], list):
            fields[name] = [fields[name]] if fields[name] else []
    for name in set(fields) - set(_LISTS):
        if isinstance(fields[name], list):
            if fields[name]:
                raise TheoryError(f"{where}: {name} is one value, not a list")
            fields[name] = ""
    # the title again as the file's first heading, for a reader of the file itself
    body = re.sub(r"\A\s*#[ \t]+[^\n]*\n", "", body, count=1)
    return fields, body.strip("\n")


# ------------------------------------------------------------ the files

@dataclass(frozen=True)
class Concept:
    """A concept: a term with a page of its own, which formulas link to

    :param name: its name in links and files, the file's name without ``.md``
    :param path: its file
    :param title: its title
    :param summary: what it is, in a sentence of plain text: the lead of its
        page, its line in the list of concepts, and what a link to it shows
        when pointed at
    :param group: the heading it's listed under
    :param symbol: its symbol, as a formula would write it (``Re_D``)
    :param terms: the words that link to it
    :param applies_to: the ``(key, value)`` pairs of a formula's
        ``applies_to`` that link to it
    :param formulas: the IDs of the formulas that define it
    :param builds_on: the names of the concepts to know first
    :param walkthrough: the name of its walkthrough, if it has one
    :param body: its text, in Markdown
    """

    name: str
    path: Path | None = None
    title: str = ""
    summary: str = ""
    group: str = ""
    symbol: str = ""
    terms: tuple = ()
    applies_to: tuple = ()
    formulas: tuple = ()
    builds_on: tuple = ()
    walkthrough: str = ""
    body: str = ""

    @property
    def file(self) -> str:
        """Its page's file, from the docs' folder"""
        return f"{CONCEPTS}/{self.name}.md"


@dataclass(frozen=True)
class Intro:
    """The introduction to a set, or to one of its pages

    :param path: its file
    :param summary: the page's lead, if it gives one (a page's description
        otherwise)
    :param builds_on: the names of the concepts to know first
    :param walkthrough: the name of its walkthrough, if it has one
    :param body: its text, in Markdown
    """

    path: Path | None = None
    summary: str = ""
    builds_on: tuple = ()
    walkthrough: str = ""
    body: str = ""


@dataclass
class Concepts:
    """The concepts of a docs build, in the order of their groups

    :param concepts: the concepts
    :param groups: the groups' names, in the order they're listed in; a
        group not named comes after them
    :param intro: the text that opens the list of concepts
    :param path: the folder they were read from
    """

    concepts: list = field(default_factory=list)
    groups: tuple = ()
    intro: str = ""
    title: str = "Concepts"
    path: Path | None = None

    def __iter__(self) -> Iterator[Concept]:
        return iter(self.concepts)

    def __len__(self) -> int:
        return len(self.concepts)

    def __bool__(self) -> bool:
        return bool(self.concepts)

    def get(self, name: str) -> Concept | None:
        """The concept named `name`, or ``None``"""
        return next((c for c in self.concepts if c.name == name), None)

    def grouped(self) -> list[tuple[str, list[Concept]]]:
        """``(group, its concepts by title)`` in the groups' order"""
        named = list(self.groups) + sorted({c.group for c in self.concepts} - set(self.groups))
        return [(g, sorted((c for c in self.concepts if c.group == g), key=lambda c: c.title.lower()))
                for g in named if any(c.group == g for c in self.concepts)]

    def leads_to(self, concept: Concept) -> list[Concept]:
        """The concepts that build on `concept`"""
        return [c for c in self.concepts if concept.name in c.builds_on]


def read_intro(path: str | Path) -> Intro | None:
    """The introduction in the file at `path`, or ``None`` if there's no such file

    :raises TheoryError: for a file that can't be read as one
    """
    path = Path(path)
    if not path.is_file():
        return None
    fields, body = _fields(path.read_text(encoding="utf-8"), str(path), _INTRO_FIELDS)
    return Intro(path.resolve(), fields.get("summary", ""), tuple(fields.get("builds_on", ())),
                 fields.get("walkthrough", ""), body)


def set_intro(formula_set: FormulaSet, page: Page | None = None) -> Intro | None:
    """A set's overview, or the introduction of one of its pages; ``None`` if it has none

    :param formula_set: the :class:`~kilojoule.formulas._sets.FormulaSet`
    :param page: one of its pages (:class:`~kilojoule.formulas._sets.Page`),
        or ``None`` for the set's own
    """
    if not formula_set.path:
        return None
    name = INDEX if page is None else f"{page.name}.md"
    return read_intro(Path(formula_set.path) / THEORY / name)


def read_concepts(folder: str | Path) -> tuple[Concepts, list[tuple]]:
    """The concepts in a ``concepts`` folder

    :returns: ``(concepts, problems)``, each problem a ``(path, message)``
        pair; a file that can't be read is left out
    """
    folder = Path(folder)
    found, problems = Concepts(path=folder.resolve() if folder.is_dir() else None), []
    if not folder.is_dir():
        return found, problems
    index = folder / INDEX
    if index.is_file():
        try:
            fields, body = _fields(index.read_text(encoding="utf-8"), str(index), _INDEX_FIELDS)
        except TheoryError as error:
            problems.append((index, str(error).removeprefix(f"{index}: ")))
        else:
            found.groups, found.intro = tuple(fields.get("groups", ())), body
            found.title = fields.get("title") or found.title
    for path in sorted(folder.glob("*.md")):
        if path.name == INDEX:
            continue
        try:
            fields, body = _fields(path.read_text(encoding="utf-8"), str(path), _CONCEPT_FIELDS)
            if not fields.get("title") or not fields.get("summary"):
                raise TheoryError(f"{path}: a concept's front matter gives its title and its summary")
            applies = []
            for pair in fields.get("applies_to", ()):
                key, equals, value = pair.partition("=")
                if not equals or not key.strip() or not value.strip():
                    raise TheoryError(f"{path}: applies_to is a list of key=value pairs, not {pair!r}")
                applies.append((key.strip(), value.strip()))
        except TheoryError as error:
            problems.append((path, str(error).removeprefix(f"{path}: ")))
            continue
        found.concepts.append(Concept(
            path.stem, path.resolve(), fields["title"], fields["summary"], fields.get("group", ""),
            fields.get("symbol", ""), tuple(fields.get("terms") or [fields["title"]]), tuple(applies),
            tuple(fields.get("formulas", ())), tuple(fields.get("builds_on", ())), fields.get("walkthrough", ""),
            body))
    return found, problems


# ------------------------------------------------------------ links to concepts

#: what a link is never put inside: math, code, a link or picture, an HTML tag
_PROTECTED = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|`[^`\n]+`|!?\[[^\]]*\]\([^)]*\)|<[^>]+>", re.S)


def plain(text: str) -> str:
    """`text` as a link's title: one line, with no quotation marks or Markdown"""
    return re.sub(r"\s+", " ", text.replace('"', "'").replace("|", "/").replace("*", "").replace("`", "")).strip()


#: a person's name before a word, as in "Newton's second law"
_SOMEONES = re.compile(r"[A-Z]\w+['’]s[ ]$")


class Linker:
    """Puts links to concepts into Markdown, where it names them

    :param concepts: the concepts
    :param target: gives the address a concept is linked by, or ``None``
        for one that has no page to link to
    """

    def __init__(self, concepts: Iterable[Concept], target: Callable[[Concept], str | None]) -> None:
        self._target = target
        self._by_term = {}
        self._by_value = {}
        for concept in concepts:
            for term in concept.terms:
                self._by_term.setdefault(_loose(term), concept)
            for pair in concept.applies_to:
                self._by_value.setdefault(pair, concept)
        # the longest first, so "thermal boundary layer" is taken before "boundary layer"
        terms = sorted(self._by_term, key=len, reverse=True)
        self._pattern = re.compile(
            r"(?<![\w-])(?:" + "|".join(re.escape(t).replace(r"\ ", "[ -]") for t in terms) + r")(?:s|es)?(?![\w-])",
            re.I) if terms else None

    def named(self, text: str) -> Concept | None:
        """The concept a term names, or ``None``"""
        return self._by_term.get(_loose(text))

    def applies(self, key: str, value: str, set_name: str = "") -> Concept | None:
        """The concept an ``applies_to`` value links to, or ``None``

        :param set_name: the formula's set: a pair a concept gives for that
            set alone (``heat_transfer.mode=convection``) comes first
        """
        return self._by_value.get((f"{set_name}.{key}", value)) or self._by_value.get((key, value))

    def _link(self, concept, text):
        target = self._target(concept)
        return text if target is None else f'[{text}]({target} "{plain(concept.summary)}")'

    def link(self, markdown: str, seen: set | None = None, every: bool = False, used: list | None = None) -> str:
        """`markdown` with each concept it names linked

        :param seen: the names of the concepts linked already, which it adds
            to: a concept in it isn't linked again
        :param every: link every concept named, whether or not it's in `seen`
        :param used: a list every concept named is added to, linked or not
        """
        if self._pattern is None or not markdown:
            return markdown
        seen = set() if seen is None else seen
        out, position = [], 0
        for protected in [*_PROTECTED.finditer(markdown), None]:
            end = protected.start() if protected else len(markdown)
            out.append(self._pattern.sub(lambda m: self._found(m, seen, every, used), markdown[position:end]))
            if protected:
                out.append(protected.group())
                position = protected.end()
        return "".join(out)

    def _found(self, match, seen, every, used):
        text = match.group()
        if text.lower().endswith("law") and _SOMEONES.search(match.string, 0, match.start()):
            return text  # Newton's second law isn't the second law of thermodynamics
        concept = self._by_term.get(_loose(text))
        for ending in ("es", "s"):  # a plural the term itself doesn't end in
            if concept is None and text.lower().endswith(ending):
                concept = self._by_term.get(_loose(text[:-len(ending)]))
        if concept is None:
            return text
        if used is not None and concept not in used:
            used.append(concept)
        if concept.name in seen and not every:
            return text
        seen.add(concept.name)
        return self._link(concept, text)

    def value(self, key: str, value: str, used: list | None = None, set_name: str = "",
              text: str | None = None) -> str:
        """An ``applies_to`` value, as a link to its concept if it has one

        :param text: what's shown, when it isn't the value as it is
        """
        concept = self.applies(key, value, set_name)
        shown = value if text is None else text
        if concept is None:
            return shown
        if used is not None and concept not in used:
            used.append(concept)
        return self._link(concept, shown)


def _loose(term):
    """A term as it's compared: its case, and a hyphen for a space, don't count"""
    return re.sub(r"[\s-]+", " ", term.strip().lower())


# ------------------------------------------------------------ a file's own links

_MARKDOWN_LINK = re.compile(r'(!?)\[((?:[^\]\\]|\\.)*)\]\(\s*([^)\s"]+)(\s+"[^"]*")?\s*\)')


def prose(text: str) -> list[tuple[bool, str]]:
    """A Markdown text in pieces, ``(is prose, text)``: a fenced code block
    isn't prose, and neither is a comment, whose lines a tool reads"""
    pieces, lines, block, fence = [], text.split("\n"), [], None
    for line in lines:
        opened = re.match(r"\s*(```+|~~~+)", line)
        if fence is None and opened:
            if block:
                pieces.append((True, "\n".join(block)))
            block, fence = [line], opened.group(1)
        elif fence is not None:
            block.append(line)
            if line.strip().startswith(fence) and line.strip().strip("`~") == "":
                pieces.append((False, "\n".join(block)))
                block, fence = [], None
        else:
            block.append(line)
    if block:
        pieces.append((fence is None, "\n".join(block)))
    return pieces


def links(text: str) -> list[str]:
    """The addresses a Markdown text links to, pictures included, outside its code"""
    return [m.group(3) for is_prose, piece in prose(text) if is_prose for m in _MARKDOWN_LINK.finditer(piece)]


def relinked(text: str, address: Callable[[str, bool], str | None]) -> str:
    """`text` with each link's address replaced by what `address` gives for
    it, ``address(target, is_picture)``; a link it gives ``None`` for is
    left as its words alone"""
    def one(match):
        picture, label, target, title = match.groups()
        found = address(target, bool(picture))
        return label if found is None else f"{picture}[{label}]({found}{title or ''})"

    return "\n".join(_MARKDOWN_LINK.sub(one, piece) if is_prose else piece for is_prose, piece in prose(text))


#: a line that names a step's recording, as the narration recorder writes it under the step's heading
_RECORDING = re.compile(r"^[ \t]*!\[[^\]]*\]\(\s*<?[^)\s>]+\.(?:mp3|m4a|ogg|oga|opus|wav)>?\s*\)[ \t]*\n?", re.I | re.M)


def unrecorded(text: str) -> str:
    """`text` without the lines that name recordings: a page's text, which isn't its slides'"""
    return _RECORDING.sub("", text)


def unlinked(text: str) -> str:
    """`text` with each link to a file as its words alone: pictures, recordings and links to the
    web stay. For a page that stands by itself, where a link to the file beside it leads nowhere"""
    def one(match):
        picture, label, target, _ = match.groups()
        if picture or re.match(r"[a-z][a-z0-9+.-]*:", target, re.I):
            return match.group()
        return label

    return "\n".join(_MARKDOWN_LINK.sub(one, piece) if is_prose else piece for is_prose, piece in prose(text))


def without_section(text: str, *titles: str) -> str:
    """`text` without the ``## `` sections whose headings start with one of `titles`"""
    kept, skipping = [], False
    for is_prose, piece in prose(text):
        if not is_prose:
            if not skipping:
                kept.append(piece)
            continue
        lines = []
        for line in piece.split("\n"):
            if line.startswith("## "):
                skipping = line[3:].strip().lower().startswith(tuple(t.lower() for t in titles))
            if not skipping:
                lines.append(line)
        kept.append("\n".join(lines))
    return "\n".join(kept)
