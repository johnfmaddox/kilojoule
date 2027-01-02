"""Problem banks: where they're found, and the problems in them
(who wrote a problem, its
license, its provenance and where it was used)

A **bank** is a folder with a ``bank.toml``, holding problem folders in
the layout, nested in folders of its own as its author likes. A
problem is registered in it by the ``problem.toml`` beside its source, which gives its
ID: the bank's prefix and a number, ``HT-0142``.

Banks are found in five places, in this order:

1. built in: folders with a ``bank.toml`` beside this module;
2. installed packages declaring a ``kilojoule.problems`` entry point,
   whose value names a package holding banks;
3. the user's own: ``problems/`` in :func:`kilojoule._params.config_dir`;
4. a course or project: ``problems/`` next to a ``kilojoule.toml`` in the
   working folder or a folder above it;
5. the banks a ``kilojoule.toml`` lists (those places' files, and the
   user's own): ``[problems] banks = ["~/Banks/heat-transfer"]``, each
   path relative to the file that lists it.

Each place is a bank itself (it has a ``bank.toml``) or holds banks, one
in each folder of its own with a ``bank.toml``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.resources
import datetime
import logging
import os
import re
import tomllib
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from collections.abc import Collection

logger = logging.getLogger(__name__)

BANK_FILE = "bank.toml"
PROBLEM_FILE = "problem.toml"
SCHEMA = 1
ENTRY_POINT_GROUP = "kilojoule.problems"
#: a bank's prefix: two to four capital letters
PREFIX_RE = re.compile(r"^[A-Z]{2,4}$")
#: a problem's ID: its bank's prefix and a number of four digits or more
ID_RE = re.compile(r"^(?P<prefix>[A-Z]{2,4})-(?P<number>\d{4,})$")
#: what a problem suits, for search (the build doesn't depend on it)
KINDS = ("example", "homework", "exam")
#: what a use of a problem was (``[[used]] kind``)
USE_KINDS = ("example", "homework", "exam", "quiz", "project", "practice")
#: where a problem came from (``[provenance] origin``)
ORIGINS = ("original", "adapted", "copied", "unknown")
#: who wrote it and on what terms it may be shared: a bank's default for its problems
RIGHTS_FIELDS = ("authors", "copyright", "license")
BANK_FIELDS = ("schema", "prefix", "title", "description", "last", "exclude", *RIGHTS_FIELDS, "applies_to")
PROBLEM_FIELDS = ("schema", "id", "title", "description", "kind", "topics", "minutes", "derived_from",
                  "formulas", "require", *RIGHTS_FIELDS, "provenance", "used", "applies_to", "vary")
PROVENANCE_FIELDS = ("origin", "source", "reference", "url", "note")
USE_FIELDS = ("course", "term", "assignment", "kind", "version", "date", "solutions", "public", "instructor",
              "note")
_SKIP_FOLDERS = {"Solution", "Student", "Instructor", "Versions", "__pycache__", "node_modules", "student"}
#: marks a variant in a list of problems, after the problem it's derived from
#: (the command line uses "->" where the terminal can't show it)
VARIANT_MARK = "↳"


class ProblemFileWarning(UserWarning):
    """A bank or problem file that couldn't be read, or a problem with
    its ID, which was skipped"""


# ------------------------------------------------------------------ terms

SEASONS = ("Winter", "Spring", "Summer", "Fall")
_SEASON_NAMES = {"w": 0, "wi": 0, "win": 0, "wint": 0, "winter": 0,
                 "sp": 1, "spr": 1, "spring": 1,
                 "su": 2, "sum": 2, "summ": 2, "summer": 2,
                 "f": 3, "fa": 3, "fal": 3, "fall": 3, "au": 3, "aut": 3, "autumn": 3}
_TERM_RE = re.compile(r"^(?:(?P<s1>[a-z]+)'?(?P<y1>\d{4}|\d{2})|(?P<y2>\d{4}|\d{2})(?P<s2>[a-z]+))$")


@dataclass(frozen=True, order=True)
class Term:
    """An academic term, ordered in time: ``Term.parse("sp23")`` is
    Spring 2023, before ``Term.parse("Summer 2023")``

    :ivar year: ``2023``
    :ivar season: 0 to 3, Winter, Spring, Summer, Fall (in a calendar year)
    """

    year: int
    season: int

    @classmethod
    def parse(cls, text: str) -> "Term":
        """A term written as ``sp23``, ``Sp 23``, ``2023sp``, ``Spring
        2023``, ``2023 Spring``, ``fa26``, ``Su26``, ``wi24`` ...

        :raises ValueError: if `text` isn't a term
        """
        if isinstance(text, Term):
            return text
        loose = re.sub(r"[\s_\-./]+", "", str(text).strip().lower())
        match = _TERM_RE.match(loose)
        if match:
            name = match.group("s1") or match.group("s2")
            year = int(match.group("y1") or match.group("y2"))
            if name in _SEASON_NAMES:
                return cls(year + 2000 if year < 100 else year, _SEASON_NAMES[name])
            if name == "s":
                raise ValueError(f"{text!r} could be Spring or Summer: write sp{year % 100:02d} or "
                                 f"su{year % 100:02d}")
        raise ValueError(f"{text!r} isn't a term: write it as sp23, su26, fa26, wi24 or Spring 2023")

    @property
    def short(self) -> str:
        """``Sp23``"""
        return f"{SEASONS[self.season][:2]}{self.year % 100:02d}"

    def __str__(self):
        return f"{SEASONS[self.season]} {self.year}"


# ------------------------------------------------- provenance and uses


@dataclass
class Provenance:
    """Where a problem came from (``[provenance]``)

    :ivar origin: ``original`` (its authors wrote it), ``adapted`` (from
        a source, changed), ``copied`` (from a source as it is) or
        ``unknown``
    :ivar source: what it was adapted or copied from, as a citation
        (``Bergman et al. (2011), Example 7.4``)
    :ivar reference: the source's key in :mod:`kilojoule.references`
    :ivar url: where the source is
    """

    origin: str = ""
    source: str = ""
    reference: str = ""
    url: str = ""
    note: str = ""

    def __bool__(self):
        return any((self.origin, self.source, self.reference, self.url, self.note))

    def __str__(self):
        text = self.origin or "origin not given"
        where = "; ".join(s for s in (self.source, self.reference and f"reference {self.reference}", self.url) if s)
        if where:
            text += f" ({'from ' if self.origin in ('adapted', 'copied') else ''}{where})"
        return text + (f". {self.note}" if self.note else "")


@dataclass
class Use:
    """One time a problem was used or handed out (a ``[[used]]`` table)

    :ivar course: ``ME321``
    :ivar term: when, a :class:`Term` (``None`` if it couldn't be read)
    :ivar assignment: what in: ``Exam 1``, ``Exam 1, P2``, ``HW 3``
    :ivar kind: ``example``, ``homework``, ``exam``, ``quiz``,
        ``project`` or ``practice``
    :ivar version: the version given, ``A``
    :ivar date: the day it was given (a :class:`datetime.date`)
    :ivar solutions: its solution was handed out too
    :ivar public: it was posted publicly (a public repository, a web
        page), not only to the class
    :ivar instructor: who used it, if not its author
    """

    course: str
    term: Optional[Term]
    assignment: str = ""
    kind: str = ""
    version: str = ""
    date: Optional[datetime.date] = None
    solutions: bool = False
    public: bool = False
    instructor: str = ""
    note: str = ""

    def __str__(self):
        text = " ".join(s for s in (self.course, str(self.term) if self.term else "?") if s)
        what = ", ".join(s for s in (self.assignment, self.kind if self.kind and self.kind.lower() not in
                                     self.assignment.lower() else "", self.version and f"version {self.version}",
                                     self.date and self.date.isoformat()) if s)
        flags = ", ".join(s for s, on in (("solutions handed out", self.solutions), ("public", self.public)) if on)
        return (text + (f": {what}" if what else "") + (f" ({flags})" if flags else "")
                + (f", by {self.instructor}" if self.instructor else "") + (f". {self.note}" if self.note else ""))


@dataclass
class Bank:
    """A folder of problems with a ``bank.toml``

    :ivar prefix: the prefix of its problems' IDs (``HT``)
    :ivar path: its folder
    :ivar place: ``built-in``, ``package``, ``user``, ``project`` or
        ``listed`` (by a ``kilojoule.toml``)
    :ivar applies_to: the facets its problems may use, and their values
    :ivar last: the highest number given so far (``bank.toml``'s
        ``last``), so a number is never given twice
    :ivar exclude: folders in it, relative to it, that aren't part of it
        (``exclude = ["0-kiloJoule"]``)
    :ivar authors, copyright, license: its problems' unless they give
        their own
    """

    prefix: str
    path: Path
    place: str
    title: str = ""
    description: str = ""
    applies_to: Dict[str, list] = field(default_factory=dict)
    last: int = 0
    exclude: Tuple[str, ...] = ()
    authors: Tuple[str, ...] = ()
    copyright: str = ""
    license: str = ""

    def __repr__(self):
        return f"Bank({self.prefix!r}, {self.title!r}, {str(self.path)!r})"


@dataclass
class Problem:
    """A problem in a bank, as its ``problem.toml`` describes it::

        problem = kj.problems.get("HT-0142")
        problem.title                     # 'Cylinder in Crossflow'
        problem.kind                      # ('example', 'exam')
        problem.applies_to["geometry"]    # 'circular cylinder'
        print(problem)                    # all of it: what it's about, its facets, its folder, when it was used

    :ivar id: its ID, such as ``HT-0142``
    :ivar title: its title
    :ivar folder: its folder
    :ivar bank: the bank it's in
    :ivar description: what it's about, in a sentence
    :ivar kind: what it suits: ``example``, ``homework``, ``exam``
    :ivar topics: the topics it covers
    :ivar minutes: about how long it takes a student
    :ivar derived_from: the ID of the problem it's a variant of
    :ivar formulas: the library formulas its solution calls, by full ID
        (``heat_transfer.churchill_bernstein``), as the build found them
    :ivar applies_to: its facets, such as its geometry and its flow
    :ivar require: what a course needs to have covered to use it
    :ivar vary: which of its given values change from version to version,
        and how
    :ivar authors: who wrote it (its bank's, when it names none)
    :ivar copyright: its copyright line, such as ``2026 John Doe`` (its
        bank's, when it has none)
    :ivar license: the terms it may be shared on: an SPDX identifier
        (``CC-BY-4.0``) or ``All rights reserved`` (its bank's, when it has
        none)
    :ivar inherited: which of ``authors``, ``copyright`` and ``license``
        are its bank's
    :ivar provenance: where it came from
    :ivar used: each time it was used or handed out, in the file's order
    """

    id: str
    title: str
    folder: Path
    bank: Optional[Bank] = None
    description: str = ""
    kind: Tuple[str, ...] = ()
    topics: Tuple[str, ...] = ()
    minutes: Optional[float] = None
    derived_from: Optional[str] = None
    formulas: Tuple[str, ...] = ()
    applies_to: Dict[str, object] = field(default_factory=dict)
    require: Tuple[str, ...] = ()
    vary: Dict[str, object] = field(default_factory=dict)
    authors: Tuple[str, ...] = ()
    copyright: str = ""
    license: str = ""
    inherited: Tuple[str, ...] = ()
    provenance: Provenance = field(default_factory=Provenance)
    used: Tuple[Use, ...] = ()

    def uses(self, course: str | Sequence[str] | None = None, since: str | Term | None = None) -> List[Use]:
        """The times the problem was used, oldest first::

            problem = kj.problems.get("HT-0142")
            len(problem.uses())     # 2: it has been used twice
            for use in problem.uses(course="ME325", since="fa25"):
                print(use)          # ME325 Summer 2026: Exam 2, 2026-07-10 (solutions handed out)

        :param course: one course's uses only, by name, or several courses'
            (default: every course)
        :param since: a term, such as ``"fa25"``, for the uses in it or after
            (default: every term)
        :returns: the uses
        """
        courses = {_loose(c) for c in _strings(course)}
        since = Term.parse(since) if since is not None else None
        found = [u for u in self.used if (not courses or _loose(u.course) in courses)
                 and (since is None or (u.term is not None and u.term >= since))]
        return sorted(found, key=lambda u: (u.term or Term(0, 0), u.date or datetime.date.min))

    def last_used(self, course: str | Sequence[str] | None = None) -> Optional[Use]:
        """The latest time the problem was used::

            problem = kj.problems.get("HT-0142")
            last = problem.last_used(course="ME325")
            print(last.term, last.assignment)    # Summer 2026 Exam 2

        :param course: one course's uses only (default: every course)
        :returns: the use, or ``None`` if it hasn't been used
        """
        found = self.uses(course)
        return found[-1] if found else None

    @property
    def file(self) -> Path:
        """Its ``problem.toml``, beside its source"""
        return self.folder / PROBLEM_FILE

    @property
    def notebook(self) -> Optional[Path]:
        """Its source notebook, the one notebook at the top of its folder;
        ``None`` if the folder has none there, or more than one
        """
        from ..assignments._problem import find_problem

        try:
            return find_problem(self.folder).notebook
        except ValueError:
            return None

    @property
    def number(self) -> int:
        return int(ID_RE.match(self.id).group("number"))

    def facets(self) -> List[str]:
        """Its facets as ``name: value`` strings"""
        found = []
        for name, value in self.applies_to.items():
            for v in value if isinstance(value, (list, tuple)) else [value]:
                found.append(f"{name}: {v}")
        return found

    def __repr__(self):
        return f"Problem({self.id!r}, {self.title!r})"

    def __str__(self):
        lines = [f"{self.id}  {self.title}"]
        if self.description:
            lines.append(f"  {self.description}")

        def rights(name, value):
            return value + (" (the bank's)" if value and name in self.inherited else "")

        for label, value in (("kind", ", ".join(self.kind)), ("topics", ", ".join(self.topics)),
                             ("minutes", "" if self.minutes is None else f"{self.minutes:g}"),
                             ("derived from", self.derived_from or ""),
                             ("facets", "; ".join(self.facets())), ("formulas", ", ".join(self.formulas)),
                             ("authors", rights("authors", ", ".join(self.authors))),
                             ("copyright", rights("copyright", self.copyright)),
                             ("license", rights("license", self.license)),
                             ("provenance", str(self.provenance) if self.provenance else ""),
                             ("folder", str(self.folder))):
            if value:
                lines.append(f"  {label}: {value}")
        if self.used:
            lines.append("  used:")
            lines += [f"    {u}" for u in self.uses()]
        return "\n".join(lines)


# ---------------------------------------------------------------- reading


def _read_toml(path: Path) -> Tuple[Optional[dict], Optional[str]]:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f), None
    except OSError as error:
        return None, f"can't be read: {error}"
    except tomllib.TOMLDecodeError as error:
        return None, f"isn't valid TOML: {error}"


class _Note(str):
    """A problem with a file, and the keys it's at (``at``), for an editor
    to mark (:mod:`kilojoule.settings`)"""

    at: tuple = ()


def _note(message, *at) -> _Note:
    note = _Note(message)
    note.at = at
    return note


def _strings(value) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def read_bank(folder: Path, place: str, data: Optional[dict] = None) -> Tuple[Optional[Bank], List[Tuple[Path, str]]]:
    """The bank in `folder` (from its ``bank.toml``), and its problems
    (``(path, message)``)

    :param data: what the file says, if it isn't saved yet
    """
    path = folder / BANK_FILE
    data, error = _read_toml(path) if data is None else (data, None)
    if data is None:
        return None, [(path, error)]
    problems = []
    unknown = sorted(set(data) - set(BANK_FIELDS))
    if unknown:
        problems.append((path, _note(f"has fields kiloJoule doesn't know: {', '.join(unknown)} "
                                     f"(a bank's fields: {', '.join(BANK_FIELDS)})", *unknown[:1])))
    if data.get("schema", SCHEMA) != SCHEMA:
        problems.append((path, _note(f"is schema {data.get('schema')!r}; this kiloJoule reads schema {SCHEMA}",
                                     "schema")))
    prefix = data.get("prefix")
    if not isinstance(prefix, str) or not PREFIX_RE.match(prefix):
        problems.append((path, _note(f"needs a prefix of two to four capital letters, as in prefix = \"HT\" "
                                     f"(it has {prefix!r}); its problems are skipped", "prefix")))
        return None, problems
    applies_to = {}
    for name, values in (data.get("applies_to") or {}).items():
        applies_to[name] = list(_strings(values))
    last = data.get("last", 0)
    if not isinstance(last, int) or last < 0:
        problems.append((path, _note(f"last = {last!r} isn't a whole number; it's taken as 0", "last")))
        last = 0
    exclude = _strings(data.get("exclude"))
    for name in exclude:
        if not (folder / name).is_dir():
            problems.append((path, _note(f"exclude names {name!r}, which isn't a folder in the bank",
                                         "exclude", exclude.index(name))))
    authors, copyright_, license_ = _read_rights(data, path, problems)
    return Bank(prefix, folder, place, str(data.get("title", "")), str(data.get("description", "")),
                applies_to, last, exclude, authors, copyright_, license_), problems


def _read_rights(data: dict, path: Path, problems: list) -> Tuple[Tuple[str, ...], str, str]:
    """``authors``, ``copyright`` and ``license`` from a bank's or a
    problem's file"""
    authors = data.get("authors")
    if authors is not None and not (isinstance(authors, str) or (
            isinstance(authors, list) and all(isinstance(a, str) for a in authors))):
        problems.append((path, _note(f"authors = {authors!r} must be a name or a list of names", "authors")))
        authors = None
    found = [_strings(authors)]
    for name in ("copyright", "license"):
        value = data.get(name, "")
        if not isinstance(value, str):
            problems.append((path, _note(f"{name} = {value!r} must be a string", name)))
            value = ""
        found.append(value.strip())
    return tuple(found)


def _read_provenance(data, path: Path, problems: list, derived_from=None) -> Provenance:
    if data is None:
        return Provenance()
    if not isinstance(data, dict):
        problems.append((path, _note("provenance must be a table, [provenance]", "provenance")))
        return Provenance()
    unknown = sorted(set(data) - set(PROVENANCE_FIELDS))
    if unknown:
        problems.append((path, _note(f"[provenance] has fields kiloJoule doesn't know: {', '.join(unknown)} "
                                     f"(its fields: {', '.join(PROVENANCE_FIELDS)})", "provenance", unknown[0])))
    values = {name: str(data.get(name, "")).strip() for name in PROVENANCE_FIELDS}
    origin = values["origin"]
    if origin and origin not in ORIGINS:
        problems.append((path, _note(f"[provenance] origin = {origin!r} isn't one of {', '.join(ORIGINS)}",
                                     "provenance", "origin")))
    if origin in ("adapted", "copied") and not (values["source"] or values["reference"] or values["url"]
                                                 or derived_from):
        problems.append((path, _note(f"[provenance] says it's {origin} but not from what: give source = "
                                     "\"...\" (a citation), reference or url", "provenance", "origin")))
    return Provenance(**values)


def _read_uses(data, path: Path, problems: list) -> Tuple[Use, ...]:
    if data is None:
        return ()
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(entry, dict) for entry in data):
        problems.append((path, _note("used must be tables, one [[used]] for each time the problem was used", "used")))
        return ()
    uses, seen = [], set()
    for n, entry in enumerate(data, 1):
        where = f"[[used]] number {n}"
        unknown = sorted(set(entry) - set(USE_FIELDS))
        if unknown:
            problems.append((path, _note(f"{where} has fields kiloJoule doesn't know: {', '.join(unknown)} "
                                         f"(its fields: {', '.join(USE_FIELDS)})", "used", n - 1, unknown[0])))
        course = str(entry.get("course", "")).strip()
        if not course:
            problems.append((path, _note(f"{where} has no course", "used", n - 1, "course")))
        term = None
        if "term" not in entry:
            problems.append((path, _note(f"{where} has no term (as in term = \"Spring 2023\")",
                                         "used", n - 1, "term")))
        else:
            try:
                term = Term.parse(entry["term"])
            except ValueError as error:
                problems.append((path, _note(f"{where}: {error}", "used", n - 1, "term")))
        kind = str(entry.get("kind", "")).strip()
        if kind and kind not in USE_KINDS:
            problems.append((path, _note(f"{where}: kind {kind!r} isn't one of {', '.join(USE_KINDS)}",
                                         "used", n - 1, "kind")))
        date = entry.get("date")
        if isinstance(date, datetime.datetime):
            date = date.date()
        elif isinstance(date, str):
            try:
                date = datetime.date.fromisoformat(date.strip())
            except ValueError:
                problems.append((path, _note(f"{where}: date = {date!r} isn't a date (write 2023-02-15)",
                                             "used", n - 1, "date")))
                date = None
        elif date is not None and not isinstance(date, datetime.date):
            problems.append((path, _note(f"{where}: date = {date!r} isn't a date (write 2023-02-15)",
                                         "used", n - 1, "date")))
            date = None
        flags = {}
        for name in ("solutions", "public"):
            value = entry.get(name, False)
            if not isinstance(value, bool):
                problems.append((path, _note(f"{where}: {name} = {value!r} must be true or false",
                                             "used", n - 1, name)))
                value = False
            flags[name] = value
        use = Use(course, term, str(entry.get("assignment", "")).strip(), kind, str(entry.get("version", "")).strip(),
                  date, flags["solutions"], flags["public"], str(entry.get("instructor", "")).strip(),
                  str(entry.get("note", "")).strip())
        key = (_loose(use.course), use.term, _loose(use.assignment), _loose(use.version))
        if course and term and key in seen:
            problems.append((path, _note(f"{where} repeats an earlier one ({use})", "used", n - 1)))
        seen.add(key)
        uses.append(use)
    return tuple(uses)


def read_problem(path: Path, bank: Optional[Bank] = None,
                 data: Optional[dict] = None) -> Tuple[Optional[Problem], List[Tuple[Path, str]]]:
    """The problem a ``problem.toml`` describes, and its
    problems (``(path, message)``); ``None`` when it has no usable ID

    :param data: what the file says, if it isn't saved yet
    """
    data, error = _read_toml(path) if data is None else (data, None)
    if data is None:
        return None, [(path, error)]
    problems = []
    unknown = sorted(set(data) - set(PROBLEM_FIELDS))
    if unknown:
        problems.append((path, _note(f"has fields kiloJoule doesn't know: {', '.join(unknown)} "
                                     f"(a problem's fields: {', '.join(PROBLEM_FIELDS)})", *unknown[:1])))
    if data.get("schema", SCHEMA) != SCHEMA:
        problems.append((path, _note(f"is schema {data.get('schema')!r}; this kiloJoule reads schema {SCHEMA}",
                                     "schema")))
    pid = data.get("id")
    match = ID_RE.match(pid) if isinstance(pid, str) else None
    if match is None:
        problems.append((path, _note(f"needs an id, its bank's prefix and a number, as in id = \"HT-0142\" "
                                     f"(it has {pid!r}); the problem is skipped", "id")))
        return None, problems
    if bank is not None and match.group("prefix") != bank.prefix:
        problems.append((path, _note(f"{pid} isn't an ID of the bank it's in, whose prefix is {bank.prefix} "
                                     f"({bank.path}); the problem is skipped", "id")))
        return None, problems
    folder = path.parent
    title = data.get("title")
    if not title:
        problems.append((path, _note("has no title", "title")))
        title = folder.name
    kind = _strings(data.get("kind"))
    for k in kind:
        if k not in KINDS:
            problems.append((path, _note(f"kind {k!r} isn't one of {', '.join(KINDS)}", "kind")))
    minutes = data.get("minutes")
    if minutes is not None and (not isinstance(minutes, (int, float)) or minutes <= 0):
        problems.append((path, _note(f"minutes = {minutes!r} isn't a positive number", "minutes")))
        minutes = None
    derived = data.get("derived_from")
    if derived is not None and (not isinstance(derived, str) or not ID_RE.match(derived)):
        problems.append((path, _note(f"derived_from = {derived!r} isn't a problem ID", "derived_from")))
        derived = None
    applies_to = data.get("applies_to") or {}
    if not isinstance(applies_to, dict):
        problems.append((path, _note("applies_to must be a table, [applies_to]", "applies_to")))
        applies_to = {}
    if bank is not None:
        for name, value in applies_to.items():
            if name not in bank.applies_to:
                problems.append((path, _note(f"applies_to has {name!r}, which the bank's {BANK_FILE} doesn't list"
                                             + (f" (it lists {', '.join(bank.applies_to)})" if bank.applies_to else ""),
                                             "applies_to", name)))
                continue
            for v in _strings(value):
                if v not in bank.applies_to[name]:
                    problems.append((path, _note(f"applies_to {name} = {v!r} isn't one of the bank's: "
                                                 f"{', '.join(bank.applies_to[name])}", "applies_to", name)))
    authors, copyright_, license_ = _read_rights(data, path, problems)
    inherited = []
    if bank is not None:  # the bank's, where the problem gives none
        for name, own, default in (("authors", authors, bank.authors), ("copyright", copyright_, bank.copyright),
                                   ("license", license_, bank.license)):
            if not own and default:
                inherited.append(name)
        authors = authors or bank.authors
        copyright_ = copyright_ or bank.copyright
        license_ = license_ or bank.license
    provenance = _read_provenance(data.get("provenance"), path, problems, derived)
    used = _read_uses(data.get("used"), path, problems)
    return Problem(pid, str(title), folder, bank, str(data.get("description", "")), kind,
                   _strings(data.get("topics")), minutes, derived, _strings(data.get("formulas")),
                   dict(applies_to), _strings(data.get("require")), dict(data.get("vary") or {}),
                   authors, copyright_, license_, tuple(inherited), provenance, used), problems


def rights_notes(problem: Problem) -> List[str]:
    """What a problem's file doesn't say about who wrote it, on what
    terms it may be shared and where it came from (``validate
    --strict``), and its sharing that its provenance asks to check"""
    notes = []
    missing = [name for name, value in (("authors", problem.authors), ("license", problem.license)) if not value]
    if missing:
        notes.append(f"gives no {' or '.join(missing)}, nor does its bank (its {BANK_FILE} can, for all "
                     "its problems)")
    if not problem.provenance.origin:
        notes.append("gives no provenance: [provenance] origin = \"original\", \"adapted\", \"copied\" "
                     "or \"unknown\"")
    if problem.provenance.origin in ("adapted", "copied", "unknown"):
        shared = [u for u in problem.used if u.public]
        if shared:
            notes.append(f"is {problem.provenance.origin} ({problem.provenance.source or 'source not given'}) "
                         f"and was posted publicly ({shared[-1]}): check the source's terms allow it")
    return notes


def problem_files(bank_folder: Path, exclude: tuple[str, ...] = ()) -> Tuple[List[Path], List[Path]]:
    """``(registered, unregistered)``: the ``problem.toml`` files under a
    bank's folder, and its problem folders (in the layout, with an
    ``Instructor`` folder) without one, less the folders `exclude` names
    (relative to the bank)"""
    registered, unregistered = [], []
    skipped = {(bank_folder / name).resolve() for name in exclude}
    for directory, folders, files in os.walk(bank_folder):
        here = Path(directory)
        if here.resolve() in skipped:
            folders[:] = []
            continue
        if (here / PROBLEM_FILE).is_file():
            registered.append(here / PROBLEM_FILE)
        elif (here / "Instructor").is_dir() and any(here.glob("*.ipynb")):
            unregistered.append(here)
        folders[:] = sorted(f for f in folders if not f.startswith(".") and f not in _SKIP_FOLDERS
                            and not (here / f / BANK_FILE).is_file())  # a bank inside a bank is its own
    return registered, unregistered


# --------------------------------------------------------------- finding


def _listed_banks(start=None) -> List[Path]:
    """The banks ``kilojoule.toml`` files list: ``[problems] banks``"""
    from .._params import definition_files

    found = []
    for path in definition_files(start):
        data, _ = _read_toml(path)
        listed = ((data or {}).get("problems") or {}).get("banks") or []
        for entry in [listed] if isinstance(listed, str) else listed:
            folder = Path(os.path.expanduser(str(entry)))
            found.append(folder if folder.is_absolute() else (path.parent / folder))
    return found


def roots(start: Path | None = None) -> List[Tuple[str, Optional[Path], str]]:
    """The places banks are found, in order: ``(place, folder, what)``"""
    from .._params import CONFIG_FILE, config_dir

    found = [("built-in", Path(__file__).parent, "kiloJoule")]
    try:
        points = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    except Exception as error:  # a broken installed package
        logger.debug("entry points: %s", error)
        points = []
    for point in points:
        try:
            found.append(("package", Path(str(importlib.resources.files(point.value))), point.name))
        except Exception as error:
            found.append(("package", None, f"{point.name}: {error}"))
    found.append(("user", config_dir() / "problems", "your own"))
    folder = Path(start or Path.cwd()).resolve()
    for directory in (folder, *folder.parents):
        if (directory / CONFIG_FILE).is_file() and (directory / "problems").is_dir():
            found.append(("project", directory / "problems", str(directory / CONFIG_FILE)))
    for listed in _listed_banks(start):
        found.append(("listed", listed, "kilojoule.toml"))
    return found


def _bank_folders(root: Path) -> List[Path]:
    if (root / BANK_FILE).is_file():
        return [root]
    if not root.is_dir():
        return []
    return [f for f in sorted(root.iterdir()) if f.is_dir() and (f / BANK_FILE).is_file()]


def enclosing_bank(path: str | Path) -> Optional[Path]:
    """The folder of the bank `path` is in (the nearest folder above it
    with a ``bank.toml``), or ``None``"""
    path = Path(path).resolve()
    for directory in (path, *path.parents):
        if (directory / BANK_FILE).is_file():
            return directory
    return None


class Library:
    """Every bank found, and their problems, read the first time they're
    used (:func:`reload` reads them again)"""

    def __init__(self) -> None:
        self._banks: Optional[Dict[str, Bank]] = None
        self._problems: Dict[str, Problem] = {}
        self._issues: List[Tuple[Optional[Path], str]] = []
        self._unregistered: List[Path] = []
        self._start = None

    def _load(self, start=None, warn=True):
        self._start = start
        banks, problems, issues, unregistered, seen = {}, {}, [], [], set()
        for place, root, what in roots(start):
            if root is None:
                issues.append((None, f"an installed package's problems can't be read: {what}"))
                continue
            if place == "listed" and not root.is_dir():
                issues.append((root, f"is listed as a problem bank ({what}) but isn't a folder"))
                continue
            folders = _bank_folders(root)
            if place == "listed" and not folders:
                issues.append((root, f"is listed as a problem bank but has no {BANK_FILE}"))
            for folder in folders:
                if folder.resolve() in seen:
                    continue
                seen.add(folder.resolve())
                bank, notes = read_bank(folder, place)
                issues += notes
                if bank is None:
                    continue
                if bank.prefix in banks:
                    issues.append((folder, f"is a second bank with the prefix {bank.prefix} (the first is "
                                           f"{banks[bank.prefix].path}); it's skipped. Give it another prefix "
                                           f"in its {BANK_FILE}"))
                    continue
                banks[bank.prefix] = bank
                registered, loose = problem_files(folder, bank.exclude)
                unregistered += loose
                for path in registered:
                    problem, notes = read_problem(path, bank)
                    issues += notes
                    if problem is None:
                        continue
                    if problem.id in problems:
                        issues.append((path, f"has the ID {problem.id}, which {problems[problem.id].file} "
                                             "has already; it's skipped. Give it a new number: "
                                             "kilojoule problems new FOLDER --renumber"))
                        continue
                    problems[problem.id] = problem
        for problem in problems.values():
            if problem.derived_from and problem.derived_from not in problems:
                issues.append((problem.file, f"derived_from = {problem.derived_from!r}, which no bank has"))
        self._banks, self._problems, self._issues, self._unregistered = banks, problems, issues, unregistered
        if warn:
            for path, message in issues:
                warnings.warn(f"{path}: {message}" if path else message, ProblemFileWarning, stacklevel=4)

    def banks(self) -> Dict[str, Bank]:
        """prefix -> :class:`Bank`"""
        if self._banks is None:
            self._load(self._start)
        return self._banks

    def forget(self) -> None:
        """Read the banks again when next asked (from the folder they
        were last read from)"""
        self._banks = None

    def problems(self) -> Dict[str, Problem]:
        """ID -> :class:`Problem`"""
        self.banks()
        return self._problems

    def reload(self, start: Path | None = None, warn: bool = True) -> None:
        """Read every bank again: after adding or editing a problem, or
        changing the working folder"""
        self._load(start, warn)

    def issues(self, strict: bool = False) -> List[Tuple[Optional[Path], str]]:
        """Every problem found in the banks' files, and each problem
        folder with no ``problem.toml``; with `strict`, each problem's
        :func:`rights_notes` too"""
        self.banks()
        found = list(self._issues) + [
            (folder, "is a problem folder with no problem.toml: "
                     "kilojoule problems new FOLDER gives it an ID")
            for folder in self._unregistered]
        if strict:
            for pid in sorted(self._problems):
                problem = self._problems[pid]
                found += [(problem.file, f"{pid} {note}") for note in rights_notes(problem)]
        return found

    def get(self, pid: str) -> Problem:
        """The problem with ID `pid` (``HT-0142``; case and a missing
        zero ignored)

        :raises KeyError: if no bank has it
        """
        problems = self.problems()
        if pid in problems:
            return problems[pid]
        match = ID_RE.match(str(pid).strip().upper()) or re.match(r"^([A-Z]{2,4})-?(\d+)$", str(pid).strip().upper())
        if match:
            key = f"{match.group(1)}-{int(match.group(2)):04d}"
            if key in problems:
                return problems[key]
        known = ", ".join(f"{b.prefix} ({b.path})" for b in self.banks().values()) or "none"
        raise KeyError(f"there's no problem {pid!r}. Banks found: {known}")

    def variants(self, pid: str) -> List[Problem]:
        """The problems derived from problem `pid`"""
        return sorted((p for p in self.problems().values() if p.derived_from == pid), key=lambda p: p.id)


# ------------------------------------------------------ IDs and new problems


def next_number(bank: Bank) -> int:
    """The next number for a problem in `bank`: after its ``last`` and
    every number its folders use"""
    used = [bank.last]
    for path in problem_files(bank.path)[0]:  # excluded folders too: their numbers stay given
        data, _ = _read_toml(path)
        match = ID_RE.match(str((data or {}).get("id", "")))
        if match and match.group("prefix") == bank.prefix:
            used.append(int(match.group("number")))
    return max(used) + 1


def set_toml_value(text: str, key: str, value: str) -> str:
    """`text` (a TOML file's top level) with ``key = value``: replacing
    the key's line (an array over several lines too), or added before
    the first table and the comment lines leading into it"""
    # the value, an array over several lines or the rest of the line, less a trailing comment
    pattern = re.compile(rf"^{re.escape(key)}[ \t]*=[ \t]*(\[[^\]]*\]|[^\n#]*?)(?=[ \t]*(#|$))", re.M)
    line = f"{key} = {value}"
    if pattern.search(text):
        return pattern.sub(lambda _: line, text, count=1)
    table = re.search(r"^\[", text, re.M)
    if table is None:
        return text.rstrip("\n") + ("\n" if text.strip() else "") + line + "\n"
    lines = text[:table.start()].split("\n")[:-1]  # the lines before the table
    start = len(lines)
    while start and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    head = "\n".join(lines[:start]).rstrip("\n")
    rest = "\n".join(lines[start:]) + ("\n" if start < len(lines) else "")
    return (head + "\n" if head else "") + line + "\n\n" + rest + text[table.start():]


def toml_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def toml_list(items: Collection[str]) -> str:
    return "[" + ", ".join(toml_string(str(i)) for i in items) + "]"


_COURSE_NUMBER_RE = re.compile(
    r"^\s*(?:example|ex|homework|hw|problem|prob|exam|quiz|question)\s*[\d.]*[a-z]?\s*[:.\-–—]?\s*", re.I)


def plain_title(text: str) -> str:
    """A problem's title without its course's numbering
    (``Example 7.2: Cylinder in Crossflow`` -> ``Cylinder in Crossflow``)"""
    title = _COURSE_NUMBER_RE.sub("", text, count=1).strip()
    return title or text.strip()


def notebook_title(solution: Path) -> Optional[str]:
    """The first heading of a solution notebook, without its course's
    numbering"""
    import json

    try:
        nb = json.loads(Path(solution).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        match = re.search(r"^#+\s+(.+?)\s*#*\s*$", source, re.M)
        if match:
            return plain_title(re.sub(r"<!--.*?-->", "", match.group(1)).strip())
    return None


def formulas_used(solution: str | Path) -> List[str]:
    """The library formulas a solution notebook's code calls, qualified
    by their sets (``heat_transfer.churchill_bernstein``), sorted"""
    import json

    from .. import formulas as library

    try:
        nb = json.loads(Path(solution).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return []
    found = set()
    call = re.compile(r"\bformulas\.((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*)\s*\(")
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        for name in call.findall(source):
            try:
                formula = library.get(name)
            except (KeyError, AttributeError, TypeError):
                continue
            found.add(f"{formula.set}.{formula.id}")
    return sorted(found)


def problem_text(pid: str, title: str, kind: Collection[str] = (), formulas: Collection[str] = (),
                 description: str = "") -> str:
    """A new ``problem.toml``"""
    return "\n".join([
        f"schema = {SCHEMA}",
        f"id = {toml_string(pid)}",
        f"title = {toml_string(title)}",
        f"description = {toml_string(description)}",
        f"kind = {toml_list(kind)}",
        "topics = []",
        "# minutes = 20",
        "# derived_from = \"HT-0100\"",
        f"formulas = {toml_list(formulas)}  # the library formulas the solution calls, written by the build",
        "# authors = [\"...\"]          # who wrote it, its copyright and license: the bank's when not given",
        "# copyright = \"2026 ...\"",
        "# license = \"CC-BY-4.0\"       # an SPDX identifier, or \"All rights reserved\"",
        "",
        "[provenance]",
        "origin = \"\"   # original, adapted, copied or unknown",
        "# source = \"...\"   # what it's adapted or copied from, as a citation",
        "",
        "[applies_to]",
        "",
        "# Each time it's used, a [[used]] table: kilojoule problems used ID --course ... adds one",
        "# [[used]]",
        "# course = \"ME321\"",
        "# term = \"Spring 2023\"",
        "# assignment = \"Exam 1\"",
        "# kind = \"exam\"",
        "",
    ])


@dataclass
class NewProblem:
    """What :func:`new_problem` did"""

    id: str
    file: Path
    bank: Path
    title: str


def new_problem(folder: str | Path, bank: str | Path | None = None, title: str | None = None,
                kind: Collection[str] = (), renumber: bool = False) -> NewProblem:
    """Give a problem folder an ID: write its ``problem.toml``
    with the bank's next number, and record the number in the bank's
    ``bank.toml`` (``last``)

    :param folder: the problem folder (its source at the top;
        ``kilojoule assignments layout`` moves a notebook there)
    :param bank: the bank's folder (default: the nearest folder above
        `folder` with a ``bank.toml``)
    :param title: its title (default: the solution's first heading,
        without the course's numbering)
    :param kind: what it suits: ``example``, ``homework``, ``exam``
    :param renumber: give a problem that has an ID a new one (one whose
        ID another problem has)
    :raises ValueError: if `folder` isn't a problem folder, isn't in a
        bank, or has an ID already (without `renumber`)
    """
    from ..assignments._problem import find_problem

    found = find_problem(folder)
    bank_folder = Path(bank).resolve() if bank is not None else enclosing_bank(found.folder)
    if bank_folder is None or not (bank_folder / BANK_FILE).is_file():
        raise ValueError(f"{found.folder} isn't in a problem bank: no folder above it has a {BANK_FILE} "
                         "(give the bank's folder, bank=...)")
    for k in kind:
        if k not in KINDS:
            raise ValueError(f"kind {k!r} isn't one of {', '.join(KINDS)}")
    the_bank, notes = read_bank(bank_folder, "listed")
    if the_bank is None:
        raise ValueError("; ".join(f"{p}: {m}" for p, m in notes))
    file = found.folder / PROBLEM_FILE
    number = next_number(the_bank)
    pid = f"{the_bank.prefix}-{number:04d}"
    if file.is_file():
        if not renumber:
            data, _ = _read_toml(file)
            raise ValueError(f"{found.folder.name} has an ID already ({(data or {}).get('id')!r}, in {file}); "
                             "renumber=True (--renumber) gives it a new one")
        text = file.read_text(encoding="utf-8")
        file.write_text(set_toml_value(text, "id", toml_string(pid)), encoding="utf-8", newline="\n")
        title = (_read_toml(file)[0] or {}).get("title") or title or found.name
    else:
        title = title or notebook_title(found.notebook) or plain_title(found.name)
        file.write_text(problem_text(pid, title, kind, formulas_used(found.notebook)), encoding="utf-8",
                        newline="\n")
    bank_file = bank_folder / BANK_FILE
    text = bank_file.read_text(encoding="utf-8")
    bank_file.write_text(set_toml_value(text, "last", str(number)), encoding="utf-8", newline="\n")
    return NewProblem(pid, file, bank_folder, title)


def refresh_formulas(folder: Path) -> Optional[List[str]]:
    """Write the library formulas a problem's solution calls into its
    ``problem.toml`` (``formulas``); ``None`` if it has no
    ``problem.toml``"""
    from ..assignments._problem import find_problem

    found = find_problem(folder)
    file = found.folder / PROBLEM_FILE
    if not file.is_file():
        return None
    used = formulas_used(found.notebook)
    text = file.read_text(encoding="utf-8")
    data, _ = _read_toml(file)
    if data is not None and list(_strings(data.get("formulas"))) == used:
        return used
    file.write_text(set_toml_value(text, "formulas", toml_list(used)), encoding="utf-8", newline="\n")
    return used


def use_text(use: Use) -> str:
    """A ``[[used]]`` table for `use`"""
    lines = ["[[used]]", f"course = {toml_string(use.course)}", f"term = {toml_string(str(use.term))}"]
    for name in ("assignment", "kind", "version"):
        if getattr(use, name):
            lines.append(f"{name} = {toml_string(getattr(use, name))}")
    if use.date:
        lines.append(f"date = {use.date.isoformat()}")
    for name in ("solutions", "public"):
        if getattr(use, name):
            lines.append(f"{name} = true")
    for name in ("instructor", "note"):
        if getattr(use, name):
            lines.append(f"{name} = {toml_string(getattr(use, name))}")
    return "\n".join(lines) + "\n"


def record_use(file: str | Path, course: str, term: str, assignment: str = "", kind: str = "", version: str = "",
               date: str | None = None, solutions: bool = False, public: bool = False, instructor: str = "",
               note: str = "") -> Optional[Use]:
    """Add a ``[[used]]`` table to a problem's ``problem.toml``: it was
    used in `course` in `term` (``sp23``, ``Spring 2023``), in
    `assignment` (``Exam 1``)

    :param file: the ``problem.toml``
    :param date: the day it was given, a :class:`datetime.date` or
        ``2023-02-15``
    :param solutions: its solution was handed out too
    :param public: it was posted publicly, not only to the class
    :returns: the use added, or ``None`` if the file has it already
        (the same course, term, assignment and version)
    :raises ValueError: for a term, kind or date that can't be read, or
        no course
    """
    if not str(course).strip():
        raise ValueError("give the course it was used in")
    term = Term.parse(term)
    if kind and kind not in USE_KINDS:
        raise ValueError(f"kind {kind!r} isn't one of {', '.join(USE_KINDS)}")
    if isinstance(date, str):
        try:
            date = datetime.date.fromisoformat(date.strip())
        except ValueError:
            raise ValueError(f"date {date!r} isn't a date (write 2023-02-15)") from None
    use = Use(str(course).strip(), term, assignment.strip(), kind, version.strip(), date, bool(solutions),
              bool(public), instructor.strip(), note.strip())
    file = Path(file)
    data, error = _read_toml(file)
    if data is None:
        raise ValueError(f"{file} {error}")
    key = (_loose(use.course), use.term, _loose(use.assignment), _loose(use.version))
    for old in _read_uses(data.get("used"), file, []):
        if (_loose(old.course), old.term, _loose(old.assignment), _loose(old.version)) == key:
            return None
    text = file.read_text(encoding="utf-8").replace("\r\n", "\n")
    file.write_text(text.rstrip("\n") + "\n\n" + use_text(use), encoding="utf-8", newline="\n")
    return use


# ----------------------------------------------------------------- search


def _loose(text: str) -> str:
    """`text` folded for search: no case, accents or punctuation"""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _haystack(problem: Problem) -> str:
    parts = [problem.id, problem.title, problem.description, problem.folder.name, *problem.topics,
             *problem.kind, *problem.formulas, *problem.facets(), *problem.authors, problem.provenance.source]
    parts += [f.split(".")[-1] for f in problem.formulas]
    return " " + _loose(" ".join(parts)) + " "


def _matches(value, wanted) -> bool:
    have = {_loose(v) for v in _strings(value)}
    return any(_loose(w) in have for w in _strings(wanted))


class ProblemList(list):
    """The problems a search found, shown as a table. :meth:`search`,
    :meth:`where` and :meth:`unused` narrow it

    It's a list of the problems too, so it can be counted and gone
    through::

        found = kj.problems.search("convection", kind="exam")
        found              # the table: each one's ID, title, kind, minutes and when it was last used
        found.ids()        # ['HT-0142', 'HT-0150', 'HT-0163']
        len(found)         # 3
        for problem in found:
            print(problem.id, problem.minutes)    # HT-0142 20, and so on
    """

    def search(self, text: str = "") -> "ProblemList":
        """The problems of the list that match some words::

            exams = kj.problems.all().where(kind="exam")
            exams.search("cylinder drag")    # the exam problems with both words: HT-0142

        :param text: the words to look for, in a problem's ID, title,
            description, topics, kind, facets or formulas
        :returns: the problems that have every word
        """
        words = _loose(text).split()
        return ProblemList(p for p in self if all(f" {w}" in _haystack(p) for w in words))

    def where(self, **conditions: Any) -> "ProblemList":
        """The problems of the list that fit some conditions::

            found.where(geometry="tube bank", kind="exam")

        A condition is a facet and the value it must have, or a list of values
        of which any will do. These also work: ``kind=``, ``topic=``,
        ``formula=`` (a formula's name), ``bank=`` (a prefix),
        ``derived_from=``, ``author=``, ``license=``, ``origin=`` (where it
        came from), ``course=`` and ``term=`` (where and when it was used),
        and ``public=`` (``True`` for posted publicly at some time, ``False``
        for never).

        :param **conditions: the conditions, by name
        :returns: the problems that fit
        :raises ValueError: for a facet no bank lists, or a term that isn't
            one
        """
        known = {name for p in self if p.bank for name in p.bank.applies_to}
        found = list(self)
        for name, wanted in conditions.items():
            if name in ("author", "authors"):
                found = [p for p in found if _matches(p.authors, wanted)]
            elif name == "license":
                found = [p for p in found if _matches(p.license, wanted)]
            elif name == "origin":
                found = [p for p in found if _matches(p.provenance.origin, wanted)]
            elif name == "course":
                found = [p for p in found if p.uses(course=wanted)]
            elif name == "term":
                terms = {Term.parse(t) for t in _strings(wanted)}
                found = [p for p in found if any(u.term in terms for u in p.used)]
            elif name == "public":
                public = _truth(wanted)
                found = [p for p in found if any(u.public for u in p.used) == public]
            elif name == "kind":
                found = [p for p in found if _matches(p.kind, wanted)]
            elif name in ("topic", "topics"):
                found = [p for p in found if _matches(p.topics, wanted)]
            elif name in ("formula", "formulas"):
                found = [p for p in found if any(
                    _loose(w) in {_loose(f) for f in p.formulas} | {_loose(f.split(".")[-1]) for f in p.formulas}
                    for w in _strings(wanted))]
            elif name == "bank":
                found = [p for p in found if p.bank and _matches(p.bank.prefix, wanted)]
            elif name == "derived_from":
                found = [p for p in found if _matches(p.derived_from or "", wanted)]
            elif name in known or any(name in p.applies_to for p in found):
                found = [p for p in found if name in p.applies_to and _matches(p.applies_to[name], wanted)]
            else:
                raise ValueError(f"no bank has the facet {name!r}"
                                 + (f"; the banks' facets: {', '.join(sorted(known))}" if known else ""))
        return ProblemList(found)

    def unused(self, since: str | Term | None = None, course: str | Sequence[str] | None = None) -> "ProblemList":
        """The problems of the list that haven't been used::

            found = kj.problems.search(kind="exam")
            found.unused(since="fa25", course="ME325")    # not used in ME325 in Fall 2025 or since
            found.unused()                                # never used in any course

        :param since: a term, for the problems not used in it or after
            (default: the problems never used)
        :param course: one course, by name, or several (default: any course)
        :returns: the problems that haven't been used
        """
        return ProblemList(p for p in self if not p.uses(course, since))

    def ids(self) -> List[str]:
        return [p.id for p in self]

    def _rows(self):
        order = {p.id: p for p in self}

        def key(p):  # a variant right after the problem it's derived from
            root = p.derived_from if p.derived_from in order else p.id
            return (root, p.id != root, p.id)

        return sorted(self, key=key)

    def __str__(self):
        if not self:
            return "(no problems)"
        heads = ("ID", "Title", "Kind", "Min") + (("Last used",) if self._any_used() else ())
        rows = [(((f"  {VARIANT_MARK} " if p.derived_from in self.ids() else "") + p.id, p.title, ", ".join(p.kind),
                  "" if p.minutes is None else f"{p.minutes:g}") + ((_last_used(p),) if len(heads) > 4 else ()))
                for p in self._rows()]
        widths = [max(len(r[i]) for r in rows + [heads]) for i in range(len(heads))]
        lines = ["  ".join(h.ljust(w) for h, w in zip(heads, widths)).rstrip()]
        lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
        return "\n".join(lines)

    def _any_used(self) -> bool:
        return any(p.used for p in self)

    def __repr__(self):
        return str(self)

    def _repr_html_(self):
        import html

        used = self._any_used()
        rows = "".join(
            f"<tr><td>{'↳ ' if p.derived_from in self.ids() else ''}<code>{html.escape(p.id)}</code></td>"
            f"<td>{html.escape(p.title)}</td><td>{html.escape(', '.join(p.kind))}</td>"
            f"<td>{'' if p.minutes is None else f'{p.minutes:g}'}</td>"
            f"<td>{html.escape('; '.join(p.facets()))}</td>"
            + (f"<td>{html.escape(_last_used(p))}</td>" if used else "") + "</tr>"
            for p in self._rows())
        return ("<table><thead><tr><th>ID</th><th>Title</th><th>Kind</th><th>Minutes</th><th>Facets</th>"
                + ("<th>Last used</th>" if used else "") + f"</tr></thead><tbody>{rows}</tbody></table>")


def _last_used(problem: Problem) -> str:
    """``ME321 Su26 Exam 1``"""
    use = problem.last_used()
    if use is None:
        return ""
    return " ".join(s for s in (use.course, use.term.short if use.term else "?", use.assignment) if s)


def _truth(value) -> bool:
    if isinstance(value, (list, tuple)) and len(value) == 1:  # --where public=no
        value = value[0]
    if isinstance(value, str):
        if _loose(value) in ("true", "yes", "1", "y"):
            return True
        if _loose(value) in ("false", "no", "0", "n"):
            return False
        raise ValueError(f"{value!r} isn't true or false")
    return bool(value)
