"""Formula sets: folders of formula files, and where they're found

A set is a folder of formula files, one TOML file per formula, with an
optional ``set.toml`` giving its name, title, description, version, the
``applies_to`` values its formulas may use and the references they cite that
kiloJoule doesn't have. Sets are found in four places, in this order:

1. built in: the folders next to this module;
2. installed packages that declare a ``kilojoule.formulas`` entry point,
   whose value names a package holding sets;
3. the user's own: ``formulas/`` in :func:`kilojoule._params.config_dir`;
4. a course or project: ``formulas/`` next to a ``kilojoule.toml`` in the
   working folder (the notebook's, in Jupyter) or a folder above it.

A ``formulas/`` folder holds set folders, or is one set itself when it
has a ``set.toml``; formula files directly in it, without one, are the
set ``user`` (place 3) or ``local`` (place 4).

A set's folder may hold folders of its own, its subsets: the built-in set
``textbooks`` has one per textbook and edition, ``textbooks.bergman7``,
whose ``extends`` files apply only in a notebook that names the book
(``kj.setup(..., textbook="bergman7")``). A subset's
name is its parent's, a dot, and its own; it reads its parent's
``applies_to`` and references as well as its own. A folder holding only
subsets needs no ``set.toml``: in a course's ``formulas/``, the folder
``textbooks/cengel9/`` adds the subset ``textbooks.cengel9`` to the
built-in set.

A large set's ``set.toml`` can split its docs into pages by topic
(``[[pages]]`` and ``[[page_rules]]``, see :class:`Page`): each formula's
link then goes to the page it's on.

A file that can't be read is skipped with a :class:`FormulaFileWarning`,
so one broken file doesn't hide every formula; ``formulas.validate()``
lists every problem.
"""

from __future__ import annotations

import difflib
import importlib.metadata
import importlib.resources
import logging
import re
import tomllib
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from . import _figures, _texts
from ._formula import FIELDS, Formula, FormulaError, SCHEMA, _IDENTIFIER, _references, unknown_fields
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from ._search import FormulaList

logger = logging.getLogger(__name__)

SET_FILE = "set.toml"
ENTRY_POINT_GROUP = "kilojoule.formulas"
_SET_FIELDS = ("schema", "name", "title", "description", "version", "docs", "applies_to", "references",
               "pages", "page_rules")
_PAGE_FIELDS = ("name", "title", "description", "ids")
_PAGE_RULE_FIELDS = ("page", "where")
#: a page's name, which is part of its file's name and its address
_PAGE_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_EXTEND_FIELDS = ("schema", "extends", "references", "note", "instructions", "figures")
_REFERENCE_FIELDS = ("key", "authors", "year", "title", "publication", "volume", "pages", "doi",
                     "url", "label", "access", "note")
#: names the library itself uses, so no set or formula can have them
RESERVED_NAMES = frozenset({
    "get", "add", "reload", "sets", "ids", "problems", "validate", "search", "where", "browse",
    "docs", "figures", "Formula", "FormulaSet", "FormulaList", "FormulaError", "FormulaRangeWarning", "FormulaRangeError",
    "FormulaFileWarning", "Balance", "RangeCheck", "Case", "Symbol", "Condition", "Citation",
})


@dataclass(frozen=True)
class Page:
    """A page of a set's docs: one topic's formulas

    A set's ``set.toml`` lists its pages, in the order its docs show them,
    and the rules that say which page a formula goes on::

        [[pages]]
        name = "fins"
        title = "Fins"
        description = "Straight, pin and annular fins, and finned surfaces."
        ids = ["overall_surface_efficiency"]      # these, whatever they apply to

        [[page_rules]]
        page = "fins"
        where = { geometry = ["straight fin", "pin fin", "annular fin"] }

    A formula goes on the page that lists its ID. Otherwise it goes on the
    page of the first rule it fits, in the rules' order: a rule's ``where``
    names what the formula must apply to, with a value, a list of values
    (any of them) or ``true`` (any value at all). A formula that fits no
    rule stays on the set's own page.

    :param name: the page's name, in lower case with hyphens: its file is
        ``<set>-<name>.md``
    :param title: its title
    :param description: what's on it, in a sentence
    :param ids: the IDs of the formulas that go on it whatever they apply
        to
    """

    name: str
    title: str
    description: str = ""
    ids: tuple = ()


class FormulaFileWarning(UserWarning):
    """The warning for a formula file, or a set, that couldn't be read and
    was left out::

        kj.formulas.reload()    # with kind = "rule" in a course's formulas/me325/adiabatic_fin_efficiency.toml
        # FormulaFileWarning: ...adiabatic_fin_efficiency.toml: kind is one of law, definition,
        # correlation, model, not 'rule'

    The other formulas are read as usual. ``kj.formulas.problems()`` lists
    the files that were left out, with why.
    """


class FormulaSet:
    """A named group of formulas: those of one folder, or those added in a
    notebook

    ``kj.formulas.heat_transfer.hilpert`` reaches a formula through its
    set, and a loop over the set goes through its formulas::

        heat_transfer = kj.formulas.heat_transfer      # shown, it's a table of its formulas
        heat_transfer.title                            # 'Heat transfer'
        heat_transfer.newton_cooling                   # one of its formulas, by its ID
        "newton_cooling" in heat_transfer              # True
        laws = [f.id for f in heat_transfer if f.kind == "law"]    # 'fourier_law', 'newton_cooling', ...

    :ivar name: the set's name, such as ``"heat_transfer"``
    :ivar place: where it comes from: ``"built-in"``, ``"package"``,
        ``"user"``, ``"project"`` or ``"session"``
    :ivar path: its folder
    :ivar title: its title
    :ivar description: what it covers
    :ivar version: its version
    :ivar applies_to: what its formulas can apply to: each key, with the
        values it can take
    :ivar references: the sources its formulas can cite, by key
    :ivar formulas: its formulas, by ID
    :ivar subsets: the sets inside it, by name, such as a textbook's
    :ivar pages: the pages its docs are split into, by topic, in the
        order the docs show them; empty for a set with one page
    :ivar page_rules: what puts a formula on a page: each a page's name
        and what a formula must apply to, tried in order
    :param docs: the web address of its page of docs
    :param implicit: ``True`` for a folder of subsets with no formulas of
        its own
    """

    def __init__(self, name: str, place: str, path: Path | None = None, title: str = "", description: str = "",
                 version: str = "", applies_to: dict | None = None, references: dict | None = None, docs: str = "",
                 implicit: bool = False, pages: Sequence[Page] = (), page_rules: Sequence[tuple] = ()) -> None:
        self.name = name
        #: ``"built-in"``, ``"package"``, ``"user"``, ``"project"`` or ``"session"``
        self.place = place
        self.path = path
        self.title = title or name
        self.description = description
        self.version = version
        #: ``applies_to`` key -> the values its formulas may use (empty: not checked)
        self.applies_to = applies_to or {}
        #: key -> Reference its formulas may cite
        self.references = references if references is not None else {}  # shared with its formulas
        #: id -> Formula
        self.formulas = {}
        self._docs = docs
        #: own name -> FormulaSet: its subsets (``textbooks.bergman7``)
        self.subsets = {}
        #: the set it's a subset of, or ``None``
        self.parent = None
        #: ``(formula, fields)`` for each formula its ``extends`` files add to
        self.additions = []
        #: a folder of subsets with no ``set.toml`` or formulas of its own,
        #: which another place's set of the same name can stand in for
        self.implicit = implicit
        #: the pages its docs are split into, in order (:class:`Page`); empty for one page
        self.pages = tuple(pages)
        #: ``(page name, where)`` in the order they're tried: which page a formula goes on
        self.page_rules = tuple(page_rules)

    @property
    def docs_url(self) -> str | None:
        """The web address of the set's page of docs: the one its
        ``set.toml`` gives, or for a built-in set its page in kiloJoule's
        docs; ``None`` if it has none
        """
        if self._docs:
            return self._docs
        if self.place == "built-in":
            from .._params import params

            return params["formulas.docs_url"].rstrip("/") + f"/formulas/{self.name}.html"
        return None

    def page_of(self, formula: Formula) -> Page | None:
        """The page of the set's docs a formula is on

        :param formula: one of the set's formulas
        :returns: the page; ``None`` when the set's docs are one page, or
            the formula fits none of the set's pages and so is on the
            set's own
        """
        if not self.pages:
            return None
        pages = {page.name: page for page in self.pages}
        for page in self.pages:
            if formula.id in page.ids:
                return page
        for name, where in self.page_rules:
            if all(_applies(formula.applies_to.get(key, ()), wanted) for key, wanted in where.items()):
                return pages[name]
        return None

    def page_url(self, page: Page | None) -> str | None:
        """The web address of one of the set's pages

        It's the set's own address with a hyphen and the page's name
        before its ``.html``: ``.../heat_transfer-fins.html``.

        :param page: the page, or ``None`` for the set's own
        :returns: the address, or ``None`` if the set has no docs
        """
        url = self.docs_url
        if url is None or page is None:
            return url
        if url.endswith(".html"):
            return f"{url[:-len('.html')]}-{page.name}.html"
        return f"{url.rstrip('/')}-{page.name}"

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        found = self.__dict__.get("formulas", {}).get(name) or self.__dict__.get("subsets", {}).get(name)
        if found is not None:
            return found
        else:
            known = [*self.__dict__.get("formulas", {}), *self.__dict__.get("subsets", {})]
            hint = difflib.get_close_matches(name, known, n=1)
            raise AttributeError(
                f"the formula set {self.name!r} has no formula or subset {name!r}"
                + (f"; did you mean {hint[0]!r}?" if hint else "")) from None

    def __dir__(self):
        return [*super().__dir__(), *self.formulas, *self.subsets]

    def __iter__(self):
        return iter(self.formulas.values())

    def __len__(self):
        return len(self.formulas)

    def __contains__(self, name):
        return name in self.formulas

    def __repr__(self):
        subsets = f", {len(self.subsets)} subsets" if self.subsets else ""
        return f"<FormulaSet {self.name!r} ({self.place}): {len(self)} formulas{subsets}>"

    def search(self, text: str = "") -> FormulaList:
        """The set's formulas that match some words, as
        :func:`kilojoule.formulas.search` finds them::

            heat_transfer = kj.formulas.heat_transfer
            found = heat_transfer.search("fin efficiency")    # the fin efficiency, and formulas that use it
            found[0]          # <Formula heat_transfer.fin_efficiency: Fin efficiency>

        :param text: the words to look for
        :returns: the formulas that match
        """
        from ._search import FormulaList

        return FormulaList(self).search(text)

    def where(self, **conditions: Any) -> FormulaList:
        """The set's formulas that fit some conditions::

            heat_transfer = kj.formulas.heat_transfer
            heat_transfer.where(geometry="circular tube", regime="turbulent")   # Dittus–Boelter, Gnielinski, ...
            heat_transfer.where(geometry="circular tube", Re_D=50000)    # those whose range admits Re_D = 50000

        :param **conditions: the conditions, as :meth:`FormulaList.where`
            takes them
        :returns: the formulas that fit
        """
        from ._search import FormulaList

        return FormulaList(self).where(**conditions)

    def _repr_markdown_(self):
        lines = [f"**{self.title}** · `{self.name}` · {self.place}", ""]
        if self.description:
            lines += [_texts.markdown(self.description), ""]
        if self.subsets:
            lines += ["| Subset | Title | Formulas | Adds to |", "|---|---|---|---|"]
            for s in self.subsets.values():
                lines.append(f"| `{s.name}` | {s.title} | {len(s)} | {len(s.additions)} |")
            lines.append("")
        if self.formulas or not (self.subsets or self.additions):
            lines += ["| ID | Name | Kind | Description |", "|---|---|---|---|"]
            for f in self:
                name, description = (f._text_markdown(text).replace("|", "\\|") for text in (f.name, f.description))
                lines.append(f"| `{f.id}` | {name} | {f.kind} | {description} |")
        if self.additions:
            lines += ["Adds to:", ""]
            for formula, fields in self.additions:
                lines.append(f"- {formula._text_markdown(formula.name)} (`{formula.qualified_id}`): "
                             + additions_markdown(formula, fields, self.references))
        return "\n".join(lines) + "\n"


def additions_markdown(formula: Formula, fields: dict[str, Any], references: dict | None = None) -> str:
    """What an ``extends`` file adds to a formula, as Markdown: ``"Bergman
    et al. (2011), Eq. (7.52)"``

    :param formula: the formula it adds to
    :param fields: what the file has
    :param references: key -> Reference, the set's own, for keys
        kiloJoule doesn't have
    """
    from .. import references as _refs

    parts = []
    for key, where in _references(fields.get("references", ()), ""):
        reference = (references or {}).get(key)
        if reference is None:
            try:
                reference = _refs.get(key)
            except KeyError:
                pass
        parts.append(_texts.escaped(", ".join(filter(None, (reference.short if reference else key, where)))))
    parts += [f"{name}: {formula._text_markdown(fields[name])}" for name in ("note", "instructions") if fields.get(name)]
    if fields.get("figures"):
        parts.append(f"{len(fields['figures'])} figure(s)")
    return "; ".join(parts)


def collect(roots: list[tuple[str, Path, str | None]]) -> tuple[dict[str, FormulaSet], list[tuple], list[tuple]]:
    """The sets in `roots`, ``(place, folder, name for loose files)``
    as :meth:`Library.roots` gives them: ``(name -> FormulaSet, problems,
    extends)``, to :func:`link` next. A set named like one found earlier
    is skipped, with its subsets, except a folder of subsets alone, whose
    subsets join the earlier set's"""
    sets, problems, annotations = {}, [], []
    for place, root, loose in roots:
        if root is None:
            problems.append((None, f"an installed package's formulas can't be read: {loose}"))
            continue
        skipped = []
        for found, notes, extends in read_root(root, place, loose):
            problems += notes
            if found is None:
                continue
            if any(found.name.startswith(f"{name}.") for name in skipped):
                continue  # a subset of a set skipped below
            if found.name in sets:
                if found.implicit:  # a folder of subsets for a set loaded already
                    continue
                problems.append((found.path, f"a set named {found.name!r} is already loaded from "
                                             f"{sets[found.name].path}; this one is skipped. Rename it "
                                             f"in its {SET_FILE} (name = \"...\")"))
                skipped.append(found.name)
                continue
            sets[found.name] = found
            annotations += extends
    return sets, problems, annotations


def link(sets: dict[str, FormulaSet], annotations: list[tuple[str, Path, dict, dict]], find: Callable) -> list:
    """Join the sets read: each subset to its parent, whose ``applies_to``
    and references it reads too, and each ``extends`` file's fields to the
    formula it names (`find(name, sets)` finds it)

    :returns: the problems, ``(path, message)`` pairs
    """
    problems = []
    for name, formula_set in sets.items():
        parent_name, dot, own = name.rpartition(".")
        if not dot or parent_name not in sets:  # a session set named with a dot has no parent
            continue
        parent = sets[parent_name]
        parent.subsets[own] = formula_set
        formula_set.parent = parent
        for key, values in parent.applies_to.items():
            formula_set.applies_to.setdefault(key, values)
        for key, reference in parent.references.items():
            formula_set.references.setdefault(key, reference)
    for set_name, path, data, refs in annotations:
        try:
            target = find(data["extends"], sets)
        except LookupError as error:
            problems.append((path, f"extends {data['extends']!r}: {error}"))
            continue
        target._annotations.append((set_name, data, refs))
        sets[set_name].additions.append((target, data))
    return problems


def _normalize(text):
    """A name compared loosely: case, dashes, spaces and accents ignored
    (``"Dittus–Boelter"`` -> ``"dittus_boelter"``)"""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    for dash in "-–— ":
        text = text.replace(dash, "_")
    return text


class Library:
    """Every formula set found, loaded the first time one is used"""

    def __init__(self) -> None:
        self._sets = None
        self._problems = []
        self._session = {}

    # ---------------------------------------------------------------- finding

    @staticmethod
    def roots(start: str | Path | None = None) -> list[tuple[str, Path, str | None]]:
        """The folders sets are found in, in order: ``(place, folder,
        name for loose files)``"""
        from .._params import CONFIG_FILE, config_dir

        found = [("built-in", Path(__file__).parent, None)]
        try:
            points = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
        except Exception as error:  # a broken installed package
            logger.debug("entry points: %s", error)
            points = []
        for point in points:
            try:
                folder = Path(str(importlib.resources.files(point.value)))
            except Exception as error:
                found.append(("package", None, f"{point.name}: {error}"))
                continue
            found.append(("package", folder, point.name))
        user = config_dir() / "formulas"
        found.append(("user", user, "user"))
        folder = Path(start or Path.cwd()).resolve()
        for directory in (folder, *folder.parents):
            candidate = directory / "formulas"
            if (directory / CONFIG_FILE).is_file() and candidate.is_dir():
                if candidate.resolve() != user.resolve():
                    found.append(("project", candidate, "local"))
        return found

    # ---------------------------------------------------------------- loading

    def _load(self, start=None):
        sets, problems, annotations = collect(self.roots(start))
        for name, formulas in self._session.items():
            target = sets.get(name)
            if target is None:
                target = sets[name] = FormulaSet(name, "session")
            target.formulas.update(formulas)
        problems += link(sets, annotations, self._find)
        self._sets, self._problems = sets, problems
        for path, message in problems:
            warnings.warn(f"{path}: {message}" if path else message, FormulaFileWarning, stacklevel=4)
        return sets

    def sets(self) -> dict[str, FormulaSet]:
        """name -> :class:`FormulaSet`, loading them the first time"""
        if self._sets is None:
            self._load()
        return self._sets

    def loaded_ids(self) -> set[str]:
        """The formulas' IDs, without their sets' names: none before the
        sets are loaded, which this doesn't do"""
        return {formula_id for s in (self._sets or {}).values() for formula_id in s.formulas}

    def reload(self, start: str | Path | None = None) -> dict[str, FormulaSet]:
        """Read every set again: after adding or editing a formula file,
        or changing the working folder"""
        self._sets = None
        return self._load(start)

    @property
    def problems(self) -> list[tuple[Path, str]]:
        self.sets()
        return list(self._problems)

    # --------------------------------------------------------------- looking up

    def _find(self, name, sets=None):
        sets = self.sets() if sets is None else sets
        if "." in name:
            set_name, _, formula_id = name.rpartition(".")
            if set_name not in sets:
                raise LookupError(f"there's no formula set {set_name!r}; sets: {', '.join(sets)}")
            if formula_id not in sets[set_name].formulas:
                hint = difflib.get_close_matches(formula_id, sets[set_name].formulas, n=1)
                raise LookupError(f"the set {set_name!r} has no formula {formula_id!r}"
                                  + (f"; did you mean {hint[0]!r}?" if hint else ""))
            return sets[set_name].formulas[formula_id]
        matches = [f for s in sets.values() for f in s.formulas.values() if f.id == name]
        if not matches:
            loose = _normalize(name)
            matches = [f for s in sets.values() for f in s.formulas.values()
                       if loose in {_normalize(f.id), _normalize(f.name), *map(_normalize, f.aliases)}]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise LookupError(f"{name!r} is in more than one set: "
                              + ", ".join(f.qualified_id for f in matches)
                              + "; use the full name")
        everything = [f.id for s in sets.values() for f in s.formulas.values()]
        hint = difflib.get_close_matches(name, everything, n=1)
        places = ", ".join(f"{s.name} ({s.place})" for s in sets.values())
        raise LookupError(f"there's no formula {name!r}"
                          + (f"; did you mean {hint[0]!r}?" if hint else "")
                          + f" Sets loaded: {places}")

    def related(self, formula: Formula, name: str, formula_set: FormulaSet | None = None) -> Formula:
        """The formula `formula`'s ``see_also`` entry `name` names: an ID
        in its own set (`formula_set`, default the set of its name), else
        ``"set.id"`` or an ID, name or alias in any set

        :raises LookupError: if there's none, or more than one set has it
        """
        sets = self.sets()
        own = formula_set if formula_set is not None else sets.get(formula.set)
        if own is not None:
            if "." not in name and name in own.formulas:
                return own.formulas[name]
            sets = {**sets, own.name: own}
        return self._find(name, sets)

    def get(self, name: str) -> Formula:
        """The formula named `name`: ``"set.id"``, an ID, a name or an alias"""
        try:
            return self._find(name)
        except LookupError as error:
            raise KeyError(str(error)) from None

    def add(self, formula: Formula) -> Formula:
        """Add `formula`, defined in the notebook, for this session; one
        added again with the same set and ID replaces it"""
        if not isinstance(formula, Formula):
            raise TypeError(f"formulas.add takes a Formula, not {type(formula).__name__}")
        sets = self.sets()
        existing = sets.get(formula.set)
        if existing is not None and existing.place != "session":
            raise ValueError(f"the set {formula.set!r} comes from {existing.path}; add a formula to "
                             "it as a file, or give this one another set (Formula(..., set=\"mine\"))")
        self._session.setdefault(formula.set, {})[formula.id] = formula
        if existing is None:
            existing = sets[formula.set] = FormulaSet(formula.set, "session")
        existing.formulas[formula.id] = formula
        return formula

    def ids(self) -> list[str]:
        """Every formula's full ID, ``"set.id"``"""
        return [f.qualified_id for s in self.sets().values() for f in s]


# ------------------------------------------------------------------ reading


def read_root(root: str | Path, place: str, loose_name: str | None) -> list[tuple[FormulaSet | None, list, list]]:
    """The sets in a ``formulas/`` folder: ``(set or None, problems,
    extends)`` for each"""
    root = Path(root)
    if not root.is_dir():
        return []
    if (root / SET_FILE).is_file():
        return read_set(root, place, loose_name or root.name)
    found = []
    loose = sorted(p for p in root.glob("*.toml"))
    if loose and loose_name:
        found += read_set(root, place, loose_name, files=loose)
    for folder in _set_folders(root):
        found += read_set(folder, place, folder.name)
    return found


def _set_folders(folder):
    """The folders in `folder` that hold a set: a ``set.toml``, formula
    files, or folders that do (not ``_`` or ``.`` folders, or figures)"""
    return [p for p in sorted(Path(folder).iterdir()) if p.is_dir() and _holds_set(p)]


def _holds_set(folder):
    if folder.name.startswith(("_", ".")):
        return False
    return ((folder / SET_FILE).is_file() or any(folder.glob("*.toml"))
            or any(_holds_set(p) for p in folder.iterdir() if p.is_dir()))


def read_set(folder: str | Path, place: str, default_name: str, files: list[Path] | None = None,
             parent: str = "") -> list[tuple[FormulaSet | None, list, list]]:
    """One set and its subsets, each ``(FormulaSet or None, problems,
    extends)``, the set first

    :param parent: the name of the set it's a subset of, if it is one
    """
    folder = Path(folder)
    found = _read_one(folder, place, default_name, files, parent)
    results = [found]
    if files is None and found[0] is not None:  # a set that can't be read has no subsets
        for sub in _set_folders(folder):
            results += read_set(sub, place, sub.name, parent=found[0].name)
    return results


def _read_one(folder, place, default_name, files=None, parent=""):
    """One set's formulas: ``(FormulaSet or None, problems, extends)``"""
    problems, extends = [], []
    data = {}
    set_file = folder / SET_FILE
    if files is None and set_file.is_file():
        try:
            data = _read_toml(set_file)
            _check_set(data, set_file)
        except FormulaError as error:
            return None, [(set_file, str(error).removeprefix(f"{set_file}: "))], []
    name = data.get("name", default_name)
    if not _IDENTIFIER.match(name or "") or name in RESERVED_NAMES:
        return None, [(folder, f"the set name {name!r} must be a Python name and not one of "
                               "the library's own; give it one in set.toml (name = \"...\")")], []
    if parent:
        name = f"{parent}.{name}"
    try:
        references = {r["key"]: _reference(r, set_file) for r in data.get("references", [])}
    except FormulaError as error:
        return None, [(set_file, str(error))], []
    implicit = files is None and not set_file.is_file() and not any(folder.glob("*.toml"))
    found = FormulaSet(name, place, folder, data.get("title", ""), data.get("description", ""),
                       data.get("version", ""), {k: tuple(v) for k, v in data.get("applies_to", {}).items()},
                       references, data.get("docs", ""), implicit,
                       pages=[Page(p["name"], p["title"], p.get("description", ""), tuple(p.get("ids", ())))
                              for p in data.get("pages", [])],
                       page_rules=[(r["page"], {key: wanted if wanted is True else tuple([wanted] if isinstance(
                           wanted, str) else wanted) for key, wanted in r["where"].items()})
                           for r in data.get("page_rules", [])])
    for path in files if files is not None else sorted(folder.glob("*.toml")):
        if path.name == SET_FILE:
            continue
        try:
            fields = _read_toml(path)
            if "extends" in fields:
                extra = set(fields) - set(_EXTEND_FIELDS)
                if extra:
                    # a formula's own fields are refused on purpose; others may be newer
                    unknown = set(extra) - set(FIELDS)
                    raise FormulaError(f"{path}: a file that extends another formula only adds "
                                       f"{', '.join(_EXTEND_FIELDS[2:])}, not {', '.join(sorted(extra))}"
                                       + (unknown_fields(unknown) if unknown else ""))
                _references(fields.get("references", ()), path)
                if "figures" in fields:
                    try:
                        fields["figures"] = _figures.parse(fields["figures"], path.parent, str(path),
                                                           inside=folder, added_by=name)
                    except _figures.FigureError as error:
                        raise FormulaError(str(error)) from None
                extends.append((name, path, fields, references))
                continue
            extra = set(fields) - set(FIELDS)
            if extra:
                raise FormulaError(f"{path}: it has {', '.join(sorted(extra))}, which a formula file "
                                   f"doesn't take; its fields are {', '.join(FIELDS)}" + unknown_fields(extra))
            if "schema" not in fields:
                raise FormulaError(f"{path}: it needs schema = {SCHEMA}, the format it's written in")
            for required in ("name", "kind"):
                if required not in fields:
                    raise FormulaError(f"{path}: it needs a {required}")
            if path.stem in RESERVED_NAMES:
                raise FormulaError(f"{path}: {path.stem!r} is a name the library uses; rename the file")
            formula = Formula(path.stem, set=name, source=path, **fields)
        except FormulaError as error:
            problems.append((path, str(error).removeprefix(f"{path}: ")))
            continue
        formula._set_references = references
        found.formulas[formula.id] = formula
    return found, problems, extends


def _read_toml(path):
    try:
        with open(path, "rb") as file:
            return tomllib.load(file)
    except tomllib.TOMLDecodeError as error:
        raise FormulaError(f"{path}: it isn't valid TOML: {error}") from None
    except OSError as error:
        raise FormulaError(f"{path}: it can't be read: {error}") from None


def _check_set(data, path):
    extra = set(data) - set(_SET_FIELDS)
    if extra:
        raise FormulaError(f"{path}: it has {', '.join(sorted(extra))}; a set.toml takes "
                           f"{', '.join(_SET_FIELDS)}" + unknown_fields(extra))
    if data.get("schema", SCHEMA) != SCHEMA:
        raise FormulaError(f"{path}: schema {data['schema']!r}; this version reads schema {SCHEMA}")
    applies = data.get("applies_to", {})
    if not isinstance(applies, dict) or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in applies.values()):
        raise FormulaError(f"{path}: applies_to is a table, key = [values]")
    if not isinstance(data.get("references", []), list):
        raise FormulaError(f"{path}: references is a list of tables, [[references]]")
    if not isinstance(data.get("docs", ""), str):
        raise FormulaError(f"{path}: docs is the web address of the set's docs page, as a string")
    _check_pages(data, path)


def _check_pages(data, path):
    """Raise :class:`FormulaError` for ``[[pages]]`` or ``[[page_rules]]`` that can't be followed"""
    pages, rules = data.get("pages", []), data.get("page_rules", [])
    if not isinstance(pages, list) or not all(isinstance(p, dict) for p in pages):
        raise FormulaError(f"{path}: pages is a list of tables, [[pages]]")
    if not isinstance(rules, list) or not all(isinstance(r, dict) for r in rules):
        raise FormulaError(f"{path}: page_rules is a list of tables, [[page_rules]]")
    names = []
    for page in pages:
        extra = set(page) - set(_PAGE_FIELDS)
        if extra:
            raise FormulaError(f"{path}: a page has {', '.join(sorted(extra))}; it takes {', '.join(_PAGE_FIELDS)}")
        name = page.get("name")
        if not isinstance(name, str) or not _PAGE_NAME.fullmatch(name):
            raise FormulaError(f"{path}: a page's name is lower-case letters, digits and hyphens "
                               f"(name = \"free-convection\"), not {name!r}")
        if name in names:
            raise FormulaError(f"{path}: two pages are named {name!r}")
        names.append(name)
        if not isinstance(page.get("title"), str) or not page["title"].strip():
            raise FormulaError(f"{path}: the page {name!r} needs a title")
        if not isinstance(page.get("description", ""), str):
            raise FormulaError(f"{path}: the page {name!r}: its description is text")
        ids = page.get("ids", [])
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise FormulaError(f"{path}: the page {name!r}: ids is a list of formula IDs")
    if rules and not pages:
        raise FormulaError(f"{path}: page_rules without pages: list the pages first, [[pages]]")
    applies = data.get("applies_to", {})
    for rule in rules:
        extra = set(rule) - set(_PAGE_RULE_FIELDS)
        if extra or "page" not in rule or "where" not in rule:
            raise FormulaError(f"{path}: a page rule takes page and where: "
                               "page = \"fins\", where = { geometry = [\"pin fin\"] }")
        if rule["page"] not in names:
            raise FormulaError(f"{path}: a page rule names the page {rule['page']!r}, which isn't one of "
                               f"{', '.join(names)}")
        where = rule["where"]
        if not isinstance(where, dict) or not where:
            raise FormulaError(f"{path}: a page rule's where is a table of what a formula applies to: "
                               "where = { phase = true }")
        for key, wanted in where.items():
            values = [wanted] if isinstance(wanted, str) else wanted
            if wanted is not True and not (isinstance(values, list) and values
                                           and all(isinstance(v, str) for v in values)):
                raise FormulaError(f"{path}: a page rule's {key} is a value, a list of values, or true for any")
            if applies and key not in applies:
                raise FormulaError(f"{path}: a page rule has {key!r}, which isn't one of the set's applies_to keys"
                                   + _nearest(key, applies))
            if applies and wanted is not True:
                for value in values:
                    if value not in applies[key]:
                        raise FormulaError(f"{path}: a page rule has {key} = {value!r}, which the set's "
                                           f"applies_to doesn't list" + _nearest(value, applies[key]))


def _nearest(word, choices):
    close = difflib.get_close_matches(word, list(choices), n=1)
    return f". Did you mean {close[0]!r}?" if close else ""


def _applies(values, wanted):
    """Whether a formula's `values` for one applies_to key fit what a rule wants: any value at all
    (``True``), or one of those it lists"""
    return bool(values) if wanted is True else any(value in values for value in wanted)


def _reference(fields, path):
    from ..references import Reference

    extra = set(fields) - set(_REFERENCE_FIELDS)
    missing = {"key", "authors", "year", "title", "publication"} - set(fields)
    if extra or missing:
        raise FormulaError(f"{path}: a reference has key, authors, year, title, publication and "
                           f"optionally volume, pages, doi, url, label, access, note"
                           + (f"; it lacks {', '.join(sorted(missing))}" if missing else "")
                           + (f"; it has {', '.join(sorted(extra))}" if extra else "")
                           + (unknown_fields(extra) if extra else ""))
    fields = dict(fields)
    fields["authors"] = tuple(fields["authors"])
    return Reference(**fields)


#: the library, loaded the first time it's used
library = Library()
