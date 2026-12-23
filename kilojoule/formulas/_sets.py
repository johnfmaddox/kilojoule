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

A file that can't be read is skipped with a :class:`FormulaFileWarning`,
so one broken file doesn't hide every formula; ``formulas.validate()``
lists every problem.
"""

import difflib
import importlib.metadata
import importlib.resources
import logging
import tomllib
import unicodedata
import warnings
from pathlib import Path

from . import _figures
from ._formula import FIELDS, Formula, FormulaError, SCHEMA, _IDENTIFIER, _references, unknown_fields

logger = logging.getLogger(__name__)

SET_FILE = "set.toml"
ENTRY_POINT_GROUP = "kilojoule.formulas"
_SET_FIELDS = ("schema", "name", "title", "description", "version", "docs", "applies_to", "references")
_EXTEND_FIELDS = ("schema", "extends", "references", "note", "instructions", "figures")
_REFERENCE_FIELDS = ("key", "authors", "year", "title", "publication", "volume", "pages", "doi",
                     "url", "label", "access", "note")
#: names the library itself uses, so no set or formula can have them
RESERVED_NAMES = frozenset({
    "get", "add", "reload", "sets", "ids", "problems", "validate", "search", "where", "browse",
    "docs", "figures", "Formula", "FormulaSet", "FormulaList", "FormulaError", "FormulaRangeWarning", "FormulaRangeError",
    "FormulaFileWarning", "Balance", "RangeCheck", "Case", "Symbol", "Condition", "Citation",
})


class FormulaFileWarning(UserWarning):
    """A formula file or set that couldn't be read, and was skipped"""


class FormulaSet:
    """A named group of formulas, from one folder (or added in a session)

    ``formulas.heat_transfer.hilpert`` reaches a formula through its set;
    iterating gives its formulas.
    """

    def __init__(self, name, place, path=None, title="", description="", version="",
                 applies_to=None, references=None, docs=""):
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
        self.references = references or {}
        #: id -> Formula
        self.formulas = {}
        self._docs = docs

    @property
    def docs_url(self):
        """The web address of its docs page: set.toml's ``docs``, or for a
        built-in set its page in kiloJoule's docs (``params["formulas.docs_url"]``);
        ``None`` if it has none"""
        if self._docs:
            return self._docs
        if self.place == "built-in":
            from .._params import params

            return params["formulas.docs_url"].rstrip("/") + f"/formulas/{self.name}.html"
        return None

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self.__dict__["formulas"][name]
        except KeyError:
            hint = difflib.get_close_matches(name, self.__dict__.get("formulas", {}), n=1)
            raise AttributeError(
                f"the formula set {self.name!r} has no formula {name!r}"
                + (f"; did you mean {hint[0]!r}?" if hint else "")) from None

    def __dir__(self):
        return [*super().__dir__(), *self.formulas]

    def __iter__(self):
        return iter(self.formulas.values())

    def __len__(self):
        return len(self.formulas)

    def __contains__(self, name):
        return name in self.formulas

    def __repr__(self):
        return f"<FormulaSet {self.name!r} ({self.place}): {len(self)} formulas>"

    def search(self, text=""):
        """Its formulas matching `text`, as :func:`kilojoule.formulas.search` finds them"""
        from ._search import FormulaList

        return FormulaList(self).search(text)

    def where(self, **conditions):
        """Its formulas that fit `conditions`: see :meth:`FormulaList.where`"""
        from ._search import FormulaList

        return FormulaList(self).where(**conditions)

    def _repr_markdown_(self):
        lines = [f"**{self.title}** · `{self.name}` · {self.place}", ""]
        if self.description:
            lines += [self.description, ""]
        lines += ["| ID | Name | Kind | Description |", "|---|---|---|---|"]
        for f in self:
            lines.append(f"| `{f.id}` | {f.name} | {f.kind} | {f.description} |")
        return "\n".join(lines) + "\n"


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

    def __init__(self):
        self._sets = None
        self._problems = []
        self._session = {}

    # ---------------------------------------------------------------- finding

    @staticmethod
    def roots(start=None):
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
        sets, problems, annotations = {}, [], []
        for place, root, loose in self.roots(start):
            if root is None:
                problems.append((None, f"an installed package's formulas can't be read: {loose}"))
                continue
            for found, notes, extends in read_root(root, place, loose):
                problems += notes
                if found is None:
                    continue
                if found.name in sets:
                    problems.append((found.path, f"a set named {found.name!r} is already loaded from "
                                                 f"{sets[found.name].path}; this one is skipped. Rename it "
                                                 f"in its {SET_FILE} (name = \"...\")"))
                    continue
                sets[found.name] = found
                annotations += extends
        for name, formulas in self._session.items():
            target = sets.get(name)
            if target is None:
                target = sets[name] = FormulaSet(name, "session")
            target.formulas.update(formulas)
        for set_name, path, data, refs in annotations:
            try:
                target = self._find(data["extends"], sets)
            except LookupError as error:
                problems.append((path, f"extends {data['extends']!r}: {error}"))
                continue
            target._annotations.append((set_name, data, refs))
        self._sets, self._problems = sets, problems
        for path, message in problems:
            warnings.warn(f"{path}: {message}" if path else message, FormulaFileWarning, stacklevel=4)
        return sets

    def sets(self):
        """name -> :class:`FormulaSet`, loading them the first time"""
        if self._sets is None:
            self._load()
        return self._sets

    def reload(self, start=None):
        """Read every set again: after adding or editing a formula file,
        or changing the working folder"""
        self._sets = None
        return self._load(start)

    @property
    def problems(self):
        self.sets()
        return list(self._problems)

    # --------------------------------------------------------------- looking up

    def _find(self, name, sets=None):
        sets = self.sets() if sets is None else sets
        if "." in name:
            set_name, _, formula_id = name.partition(".")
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

    def related(self, formula, name, formula_set=None):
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

    def get(self, name):
        """The formula named `name`: ``"set.id"``, an ID, a name or an alias"""
        try:
            return self._find(name)
        except LookupError as error:
            raise KeyError(str(error)) from None

    def add(self, formula):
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

    def ids(self):
        """Every formula's full ID, ``"set.id"``"""
        return [f.qualified_id for s in self.sets().values() for f in s]


# ------------------------------------------------------------------ reading


def read_root(root, place, loose_name):
    """The sets in a ``formulas/`` folder: ``(set or None, problems,
    extends)`` for each"""
    root = Path(root)
    if not root.is_dir():
        return []
    if (root / SET_FILE).is_file():
        return [read_set(root, place, loose_name or root.name)]
    found = []
    loose = sorted(p for p in root.glob("*.toml"))
    if loose and loose_name:
        found.append(read_set(root, place, loose_name, files=loose))
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name.startswith(("_", ".")):
            continue
        if (folder / SET_FILE).is_file() or any(folder.glob("*.toml")):
            found.append(read_set(folder, place, folder.name))
    return found


def read_set(folder, place, default_name, files=None):
    """One set's formulas: ``(FormulaSet or None, problems, extends)``"""
    folder = Path(folder)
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
    try:
        references = {r["key"]: _reference(r, set_file) for r in data.get("references", [])}
    except FormulaError as error:
        return None, [(set_file, str(error))], []
    found = FormulaSet(name, place, folder, data.get("title", ""), data.get("description", ""),
                       data.get("version", ""), {k: tuple(v) for k, v in data.get("applies_to", {}).items()},
                       references, data.get("docs", ""))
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
