"""Problem banks: where they're found, and the problems in them
(roadmap feature 22, step 1, D127, D128, D133)

A **bank** is a folder with a ``bank.toml``, holding problem folders in
the D123 layout, nested in folders of its own as its author likes. A
problem is registered in it by ``Solution/problem.toml``, which gives its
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
import logging
import os
import re
import tomllib
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

BANK_FILE = "bank.toml"
PROBLEM_FILE = "problem.toml"
SCHEMA = 1
ENTRY_POINT_GROUP = "kilojoule.problems"
#: a bank's prefix: two to four capital letters
PREFIX_RE = re.compile(r"^[A-Z]{2,4}$")
#: a problem's ID: its bank's prefix and a number of four digits or more
ID_RE = re.compile(r"^(?P<prefix>[A-Z]{2,4})-(?P<number>\d{4,})$")
#: what a problem suits, for search (the build doesn't depend on it, D124)
KINDS = ("example", "homework", "exam")
BANK_FIELDS = ("schema", "prefix", "title", "description", "last", "exclude", "applies_to")
PROBLEM_FIELDS = ("schema", "id", "title", "description", "kind", "topics", "minutes", "derived_from",
                  "formulas", "require", "applies_to", "vary")
_SKIP_FOLDERS = {"Solution", "__pycache__", "node_modules", "student"}


class ProblemFileWarning(UserWarning):
    """A bank or problem file that couldn't be read, or a problem with
    its ID, which was skipped"""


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
    """

    prefix: str
    path: Path
    place: str
    title: str = ""
    description: str = ""
    applies_to: Dict[str, list] = field(default_factory=dict)
    last: int = 0
    exclude: Tuple[str, ...] = ()

    def __repr__(self):
        return f"Bank({self.prefix!r}, {self.title!r}, {str(self.path)!r})"


@dataclass
class Problem:
    """A problem in a bank, from its ``Solution/problem.toml`` (D128)

    :ivar id: ``HT-0142``
    :ivar folder: the problem folder (D123)
    :ivar bank: the bank it's in
    :ivar kind: what it suits: ``example``, ``homework``, ``exam``
    :ivar minutes: about how long it takes a student
    :ivar derived_from: the ID of the problem it's a variant of
    :ivar formulas: the library formulas its solution calls, qualified
        (``heat_transfer.churchill_bernstein``), as the build found them
    :ivar applies_to: its facets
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

    @property
    def file(self) -> Path:
        """its ``Solution/problem.toml``"""
        return self.folder / "Solution" / PROBLEM_FILE

    @property
    def solution(self) -> Optional[Path]:
        """its solution notebook, ``Solution/<name>-Solution.ipynb``
        (``None`` if the folder has none, or more than one)"""
        from ..assignments._problem import find_problem

        try:
            return find_problem(self.folder).solution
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
        for label, value in (("kind", ", ".join(self.kind)), ("topics", ", ".join(self.topics)),
                             ("minutes", "" if self.minutes is None else f"{self.minutes:g}"),
                             ("derived from", self.derived_from or ""),
                             ("facets", "; ".join(self.facets())), ("formulas", ", ".join(self.formulas)),
                             ("folder", str(self.folder))):
            if value:
                lines.append(f"  {label}: {value}")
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


def _strings(value) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def read_bank(folder: Path, place: str) -> Tuple[Optional[Bank], List[Tuple[Path, str]]]:
    """The bank in `folder` (from its ``bank.toml``), and its problems
    (``(path, message)``)"""
    path = folder / BANK_FILE
    data, error = _read_toml(path)
    if data is None:
        return None, [(path, error)]
    problems = []
    unknown = sorted(set(data) - set(BANK_FIELDS))
    if unknown:
        problems.append((path, f"has fields kiloJoule doesn't know: {', '.join(unknown)} "
                               f"(a bank's fields: {', '.join(BANK_FIELDS)})"))
    if data.get("schema", SCHEMA) != SCHEMA:
        problems.append((path, f"is schema {data.get('schema')!r}; this kiloJoule reads schema {SCHEMA}"))
    prefix = data.get("prefix")
    if not isinstance(prefix, str) or not PREFIX_RE.match(prefix):
        problems.append((path, f"needs a prefix of two to four capital letters, as in prefix = \"HT\" "
                               f"(it has {prefix!r}); its problems are skipped"))
        return None, problems
    applies_to = {}
    for name, values in (data.get("applies_to") or {}).items():
        applies_to[name] = list(_strings(values))
    last = data.get("last", 0)
    if not isinstance(last, int) or last < 0:
        problems.append((path, f"last = {last!r} isn't a whole number; it's taken as 0"))
        last = 0
    exclude = _strings(data.get("exclude"))
    for name in exclude:
        if not (folder / name).is_dir():
            problems.append((path, f"exclude names {name!r}, which isn't a folder in the bank"))
    return Bank(prefix, folder, place, str(data.get("title", "")), str(data.get("description", "")),
                applies_to, last, exclude), problems


def read_problem(path: Path, bank: Optional[Bank] = None) -> Tuple[Optional[Problem], List[Tuple[Path, str]]]:
    """The problem a ``Solution/problem.toml`` describes, and its
    problems (``(path, message)``); ``None`` when it has no usable ID"""
    data, error = _read_toml(path)
    if data is None:
        return None, [(path, error)]
    problems = []
    unknown = sorted(set(data) - set(PROBLEM_FIELDS))
    if unknown:
        problems.append((path, f"has fields kiloJoule doesn't know: {', '.join(unknown)} "
                               f"(a problem's fields: {', '.join(PROBLEM_FIELDS)})"))
    if data.get("schema", SCHEMA) != SCHEMA:
        problems.append((path, f"is schema {data.get('schema')!r}; this kiloJoule reads schema {SCHEMA}"))
    pid = data.get("id")
    match = ID_RE.match(pid) if isinstance(pid, str) else None
    if match is None:
        problems.append((path, f"needs an id, its bank's prefix and a number, as in id = \"HT-0142\" "
                               f"(it has {pid!r}); the problem is skipped"))
        return None, problems
    if bank is not None and match.group("prefix") != bank.prefix:
        problems.append((path, f"{pid} isn't an ID of the bank it's in, whose prefix is {bank.prefix} "
                               f"({bank.path}); the problem is skipped"))
        return None, problems
    folder = path.parent.parent
    title = data.get("title")
    if not title:
        problems.append((path, "has no title"))
        title = folder.name
    kind = _strings(data.get("kind"))
    for k in kind:
        if k not in KINDS:
            problems.append((path, f"kind {k!r} isn't one of {', '.join(KINDS)}"))
    minutes = data.get("minutes")
    if minutes is not None and (not isinstance(minutes, (int, float)) or minutes <= 0):
        problems.append((path, f"minutes = {minutes!r} isn't a positive number"))
        minutes = None
    derived = data.get("derived_from")
    if derived is not None and (not isinstance(derived, str) or not ID_RE.match(derived)):
        problems.append((path, f"derived_from = {derived!r} isn't a problem ID"))
        derived = None
    applies_to = data.get("applies_to") or {}
    if not isinstance(applies_to, dict):
        problems.append((path, "applies_to must be a table, [applies_to]"))
        applies_to = {}
    if bank is not None:
        for name, value in applies_to.items():
            if name not in bank.applies_to:
                problems.append((path, f"applies_to has {name!r}, which the bank's {BANK_FILE} doesn't list"
                                 + (f" (it lists {', '.join(bank.applies_to)})" if bank.applies_to else "")))
                continue
            for v in _strings(value):
                if v not in bank.applies_to[name]:
                    problems.append((path, f"applies_to {name} = {v!r} isn't one of the bank's: "
                                           f"{', '.join(bank.applies_to[name])}"))
    return Problem(pid, str(title), folder, bank, str(data.get("description", "")), kind,
                   _strings(data.get("topics")), minutes, derived, _strings(data.get("formulas")),
                   dict(applies_to), _strings(data.get("require")), dict(data.get("vary") or {})), problems


def problem_files(bank_folder: Path, exclude=()) -> Tuple[List[Path], List[Path]]:
    """``(registered, unregistered)``: the ``Solution/problem.toml`` files
    under a bank's folder, and its problem folders without one, less the
    folders `exclude` names (relative to the bank)"""
    registered, unregistered = [], []
    skipped = {(bank_folder / name).resolve() for name in exclude}
    for directory, folders, files in os.walk(bank_folder):
        here = Path(directory)
        if here.resolve() in skipped:
            folders[:] = []
            continue
        solution = here / "Solution"
        if solution.is_dir():
            if (solution / PROBLEM_FILE).is_file():
                registered.append(solution / PROBLEM_FILE)
            elif any(solution.glob("*-Solution.ipynb")):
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


def roots(start=None) -> List[Tuple[str, Optional[Path], str]]:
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


def enclosing_bank(path) -> Optional[Path]:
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

    def __init__(self):
        self._banks: Optional[Dict[str, Bank]] = None
        self._problems: Dict[str, Problem] = {}
        self._issues: List[Tuple[Optional[Path], str]] = []
        self._unregistered: List[Path] = []

    def _load(self, start=None, warn=True):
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
                                             "python -m kilojoule.problems new FOLDER --renumber"))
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
            self._load()
        return self._banks

    def problems(self) -> Dict[str, Problem]:
        """ID -> :class:`Problem`"""
        self.banks()
        return self._problems

    def reload(self, start=None, warn=True):
        """Read every bank again: after adding or editing a problem, or
        changing the working folder"""
        self._load(start, warn)

    def issues(self) -> List[Tuple[Optional[Path], str]]:
        """Every problem found in the banks' files, and each problem
        folder with no ``problem.toml``"""
        self.banks()
        return list(self._issues) + [
            (folder, "is a problem folder with no Solution/problem.toml: "
                     "python -m kilojoule.problems new FOLDER gives it an ID")
            for folder in self._unregistered]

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


def toml_list(items) -> str:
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


def formulas_used(solution) -> List[str]:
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


def problem_text(pid: str, title: str, kind=(), formulas=(), description="") -> str:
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
        "",
        "[applies_to]",
        "",
    ])


@dataclass
class NewProblem:
    """What :func:`new_problem` did"""

    id: str
    file: Path
    bank: Path
    title: str


def new_problem(folder, bank=None, title=None, kind=(), renumber=False) -> NewProblem:
    """Give a problem folder an ID: write its ``Solution/problem.toml``
    with the bank's next number, and record the number in the bank's
    ``bank.toml`` (``last``)

    :param folder: the problem folder (D123 layout; ``python -m
        kilojoule.assignments layout`` moves a notebook into it)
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
    file = found.source / PROBLEM_FILE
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
        title = title or notebook_title(found.solution) or plain_title(found.name)
        file.write_text(problem_text(pid, title, kind, formulas_used(found.solution)), encoding="utf-8",
                        newline="\n")
    bank_file = bank_folder / BANK_FILE
    text = bank_file.read_text(encoding="utf-8")
    bank_file.write_text(set_toml_value(text, "last", str(number)), encoding="utf-8", newline="\n")
    return NewProblem(pid, file, bank_folder, title)


def refresh_formulas(folder) -> Optional[List[str]]:
    """Write the library formulas a problem's solution calls into its
    ``problem.toml`` (``formulas``); ``None`` if it has no
    ``problem.toml``"""
    from ..assignments._problem import find_problem

    found = find_problem(folder)
    file = found.source / PROBLEM_FILE
    if not file.is_file():
        return None
    used = formulas_used(found.solution)
    text = file.read_text(encoding="utf-8")
    data, _ = _read_toml(file)
    if data is not None and list(_strings(data.get("formulas"))) == used:
        return used
    file.write_text(set_toml_value(text, "formulas", toml_list(used)), encoding="utf-8", newline="\n")
    return used


# ----------------------------------------------------------------- search


def _loose(text: str) -> str:
    """`text` folded for search: no case, accents or punctuation"""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _haystack(problem: Problem) -> str:
    parts = [problem.id, problem.title, problem.description, problem.folder.name, *problem.topics,
             *problem.kind, *problem.formulas, *problem.facets()]
    parts += [f.split(".")[-1] for f in problem.formulas]
    return " " + _loose(" ".join(parts)) + " "


def _matches(value, wanted) -> bool:
    have = {_loose(v) for v in _strings(value)}
    return any(_loose(w) in have for w in _strings(wanted))


class ProblemList(list):
    """Problems found, as a table: ``search(...)`` and ``where(...)``
    narrow it"""

    def search(self, text: str = "") -> "ProblemList":
        """The problems with every word of `text` in their ID, title,
        description, topics, kind, facets or formulas"""
        words = _loose(text).split()
        return ProblemList(p for p in self if all(f" {w}" in _haystack(p) for w in words))

    def where(self, **conditions) -> "ProblemList":
        """The problems whose facets have the values given (a value or a
        list of them, any matching): ``where(geometry="tube bank")``;
        also ``kind=``, ``topic=``, ``formula=`` (a formula's name, its
        set's optional), ``bank=`` (a prefix) and ``derived_from=``

        :raises ValueError: for a facet no bank lists
        """
        known = {name for p in self if p.bank for name in p.bank.applies_to}
        found = list(self)
        for name, wanted in conditions.items():
            if name == "kind":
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
        rows = [(("  ↳ " if p.derived_from in self.ids() else "") + p.id, p.title, ", ".join(p.kind),
                 "" if p.minutes is None else f"{p.minutes:g}") for p in self._rows()]
        widths = [max(len(r[i]) for r in rows + [("ID", "Title", "Kind", "Min")]) for i in range(4)]
        lines = ["  ".join(h.ljust(w) for h, w in zip(("ID", "Title", "Kind", "Min"), widths)).rstrip()]
        lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
        return "\n".join(lines)

    def __repr__(self):
        return str(self)

    def _repr_html_(self):
        import html

        rows = "".join(
            f"<tr><td>{'↳ ' if p.derived_from in self.ids() else ''}<code>{html.escape(p.id)}</code></td>"
            f"<td>{html.escape(p.title)}</td><td>{html.escape(', '.join(p.kind))}</td>"
            f"<td>{'' if p.minutes is None else f'{p.minutes:g}'}</td>"
            f"<td>{html.escape('; '.join(p.facets()))}</td></tr>"
            for p in self._rows())
        return ("<table><thead><tr><th>ID</th><th>Title</th><th>Kind</th><th>Minutes</th><th>Facets</th>"
                f"</tr></thead><tbody>{rows}</tbody></table>")
