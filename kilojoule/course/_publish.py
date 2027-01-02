r"""Publish a course's files to its students' repository

A course file is Markdown whose front matter says what students get, the
way an assignment file lists its problems; its text becomes the
repository's README::

    ---
    title: ME 325 Elements of Heat Transfer, Spring 2027
    repo: https://github.com/someone/ME325-2027sp
    solutions: true
    contents:
      .:
        - ../tools/student-repo/pyproject.toml
        - kilojoule.toml
      Examples:
        - Examples/External Flow/Cylinder in Crossflow
      Homework:
        - path: Homework/HW7.1
          release: 2027-02-16
          solutions: 2027-02-24
    ---
    Welcome to ME 325.

``kilojoule course publish ME325-2027sp.md`` copies into a
local clone of the repository every item whose ``release:`` date has
come, and the solutions of those whose ``solutions:`` date has, then
commits. Pushing is left to you.

- ``contents:`` maps each folder of the repository (``.`` is its top) to
  a list of entries. An entry is a path, relative to the course file, or
  a mapping with ``path:`` and options: ``title:`` (the name it gets in
  the repository), ``release:``, ``solutions:``, ``exclude:``.
- A problem folder gets its ``Student/`` folder, and with
  ``solutions:`` its ``Solution/`` folder: the solution handed out, its
  exports and the files it needs. Never its source or ``Instructor/``.
- An assignment file (Markdown listing ``problems:``) gets a folder with
  its worksheet and each problem folder it lists; with ``versions:``,
  each version's in ``Version B/``; with ``versions: unique``, each
  copy's folder to hand out, in ``Copy 48217/``.
- Anything else, a file or a folder, is copied as it is, except that
  problem folders inside a folder publish as problems, in their places.
- ``solutions:`` and ``release:`` at the top are the defaults for every
  entry; ``solutions:`` is ``true``, ``false`` or a date.
- ``version: C`` publishes version C of a problem (its ``Versions/C``
  folder) under the problem's own name, and
  ``vary: offering`` the version whose letter comes from the repository's
  name, so each offering's repository has its own numbers. At the top,
  either is the default for every problem; ``vary: offering`` passes over
  problems with no varied givens. ``kilojoule course versions
  COURSE_FILE --build`` builds the versions a course file names.

Publishing keeps a list of what it wrote, ``.kilojoule-published.json``,
so it removes a file that no longer belongs and never overwrites a file
someone changed in the clone (unless told to).
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, TYPE_CHECKING, Union

from ..problems._vary import version_state
from ..rubric._frontmatter import split_front_matter

if TYPE_CHECKING:
    import datetime
    from ..assignments._dealt import AssignedProblem
    from ..assignments._problem import ProblemFolder
    from ..settings import _Notes

#: the clone's list of the files publishing wrote
MANIFEST = ".kilojoule-published.json"
#: ``generated_by`` in it
GENERATED_BY = "kilojoule.course.publish"
#: never copied from a folder
IGNORED = (".ipynb_checkpoints", "__pycache__", ".git", ".DS_Store", "Thumbs.db", "*.pyc", "*.synctex.gz",
           "*.aux", "*.log", "*.fls", "*.fdb_latexmk", "*.out", ".*-Build.json", ".kilojoule-build.json")
#: entry options
OPTIONS = {"path", "title", "release", "solutions", "exclude", "version", "vary"}
#: the front matter's keys
KEYS = ("title", "repo", "clone", "release", "solutions", "exclude", "version", "vary", "contents")
#: ``vary:`` values
VARY = ("offering", "none")


class CourseFileError(ValueError):
    """The course file says something publishing can't follow; the
    message says what and where"""


@dataclass
class Entry:
    """One entry of ``contents:``

    :ivar folder: the repository folder it goes in (``.`` for the top)
    :ivar path: what it names, resolved
    :ivar written: the path as the course file writes it
    :ivar title: its name in the repository
    :ivar release: the date it's handed out (``None``: now)
    :ivar solutions: whether, or from what date, its solutions are
    :ivar exclude: names and patterns left out
    :ivar version: the version of its problems to publish (``"C"``), or
        ``None``
    :ivar vary: ``True`` for ``vary: offering``: the offering's version
        of each problem with varied givens
    :ivar offering: the offering's letter, from the repository's name
    :ivar explicit: whether ``version:`` or ``vary:`` is the entry's own,
        not the course file's default
    :ivar at: its place in the course file, ``("contents", "Homework", 0)``
    """

    folder: str
    path: Path
    written: str
    title: str
    release: Optional[_dt.date] = None
    solutions: Union[bool, _dt.date] = False
    exclude: List[str] = field(default_factory=list)
    version: Optional[str] = None
    vary: bool = False
    offering: str = "B"
    explicit: bool = False
    at: tuple = ()

    def as_written(self) -> "Entry":
        """It without versions: for an assignment file's problems, whose
        versions the assignment file gives"""
        import dataclasses

        return dataclasses.replace(self, version=None, vary=False, explicit=False)

    def released(self, on: _dt.date) -> bool:
        return self.release is None or self.release <= on

    def solutions_released(self, on: _dt.date) -> bool:
        if isinstance(self.solutions, _dt.date):
            return self.solutions <= on
        return bool(self.solutions)


@dataclass
class CourseFile:
    """A course file, read

    :ivar file: the course file
    :ivar title: its ``title:``
    :ivar repo: the repository's address (``repo:``)
    :ivar clone: the local clone publishing writes in
    :ivar body: the text below the front matter (the README)
    :ivar entries: what ``contents:`` lists, in order
    :ivar offering: the letter of this offering's versions
        (``vary: offering``), from the repository's name
    """

    file: Path
    title: str
    repo: str
    clone: Path
    body: str
    entries: List[Entry]
    offering: str = "B"


def _yaml(front: str, where: str) -> dict:
    try:
        import yaml
    except ImportError:
        raise ImportError("publishing a course needs PyYAML: pip install pyyaml "
                          "(or pip install kilojoule[course])") from None
    try:
        data = yaml.safe_load(front) or {}
    except yaml.YAMLError as e:
        raise CourseFileError(f"{where}: its front matter isn't valid YAML: {e}") from None
    if not isinstance(data, dict):
        raise CourseFileError(f"{where}: its front matter should be keys and values")
    return data


def _date(value, where: str) -> Optional[_dt.date]:
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    try:
        return _dt.date.fromisoformat(str(value).strip())
    except ValueError:
        raise CourseFileError(f"{where}: {value!r} isn't a date (write it as 2027-02-16)") from None


def _solutions(value, where: str) -> Union[bool, _dt.date]:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in ("true", "yes", "false", "no"):
        return value.strip().lower() in ("true", "yes")
    return _date(value, where)


def _patterns(value) -> List[str]:
    """``exclude:``, a name or a list of them"""
    return [str(v) for v in ([value] if isinstance(value, str) else value or [])]


def _folder(key, where: str) -> str:
    text = str(key).strip().replace("\\", "/").strip("/") or "."
    parts = PurePosixPath(text).parts
    if text != "." and (".." in parts or text.startswith("/") or ":" in text):
        raise CourseFileError(f"{where}: the folder {key!r} should be a path inside the repository")
    return "." if text in (".", "") else PurePosixPath(text).as_posix()


def offering_letter(name: str) -> str:
    """The letter of an offering's versions (``vary: offering``):
    ``B`` to ``Z``, from its repository's name (``ME325-2027sp``)"""
    from ..problems._vary import letters

    digest = hashlib.sha256(name.strip().lower().encode("utf-8")).digest()
    return letters(1, start=1 + int.from_bytes(digest[:8], "big") % 25)[0]


def _version_options(options: dict, where: str):
    """``(version, vary)`` from ``version:`` and ``vary:``"""
    from ..problems._vary import VaryError, check_letter

    version, vary = options.get("version"), options.get("vary")
    if version is not None and vary is not None:
        raise CourseFileError(f"{where}: give `version:` or `vary:`, not both")
    if version is not None:
        text = str(version).strip().upper()
        if text != "A":
            try:
                text = check_letter(text)
            except VaryError as e:
                raise CourseFileError(f"{where}: version: {e}") from None
        return text, False
    if vary is not None:
        if vary is False or str(vary).strip().lower() not in VARY:
            raise CourseFileError(f"{where}: vary: is `offering` (this offering's version of each problem) or "
                                  "`none`")
        return None, str(vary).strip().lower() == "offering"
    return None, False


def read_course_file(path: str | Path, text: str | None = None, note: _Notes | None = None) -> CourseFile:
    """Read a course file (see the module's description)

    :param text: what it says, if that isn't saved yet
    :param note: called with each thing it can't follow, and the keys
        that's at (``note(message, "contents", "Homework", 0, "release")``),
        instead of stopping at the first: for :mod:`kilojoule.settings`
    :raises CourseFileError: for anything it can't follow
    """
    path = Path(path).resolve()

    def fail(where, message, *at):
        if note is None:
            raise CourseFileError(f"{where}: {message}")
        note(message, *at)

    def value(function, given, where, *at, default=None):
        """What `function` makes of a value, or `default` once it's noted"""
        try:
            return function(given, where)
        except CourseFileError as e:
            if note is None:
                raise
            note(str(e).removeprefix(f"{where}: "), *at)
            return default

    front, body = split_front_matter(path.read_text(encoding="utf-8") if text is None else text)
    if not front.strip():
        raise CourseFileError(f"{path.name} has no front matter (--- lines at the top)")
    data = _yaml(front, path.name)
    title = str(data.get("title") or path.stem)
    repo = str(data.get("repo") or "")
    if data.get("clone"):
        clone = (path.parent / str(data["clone"])).resolve()
    elif repo:
        clone = path.parent / repo.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    else:
        fail(path.name, "give `repo:` (the repository's address) or `clone:` (the local clone to publish into)")
        clone = path.parent / path.stem
    default_release = value(_date, data.get("release"), f"{path.name}: release", "release")
    default_solutions = value(_solutions, data.get("solutions", False), f"{path.name}: solutions", "solutions",
                              default=False)
    default_exclude = _patterns(data.get("exclude"))
    default_version, default_vary = value(_version_options, data, path.name,
                                          "version" if "version" in data else "vary", default=(None, False))
    name = repo.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git") if repo else clone.name
    offering = offering_letter(name)
    contents = data.get("contents")
    if not isinstance(contents, dict) or not contents:
        fail(path.name, "`contents:` should map each folder of the repository to a list of what goes in it", "contents")
        contents = {}
    entries = []
    for key, items in contents.items():
        folder = value(_folder, key, f"{path.name}: contents", "contents", key, default=".")
        if items is None:
            continue
        if not isinstance(items, list):
            items = [items]
        listed = isinstance(contents[key], list)
        for n, item in enumerate(items):
            where, at = f"{path.name}: contents: {key}", ("contents", key, n) if listed else ("contents", key)
            if isinstance(item, dict):
                unknown = sorted(map(str, set(item) - OPTIONS))
                if unknown:
                    fail(where, f"an entry has {', '.join(unknown)}, which isn't one of {', '.join(sorted(OPTIONS))}",
                         *at, unknown[0])
                if not item.get("path"):
                    fail(where, "an entry has no `path:`", *at)
                    continue
                options = item
            else:
                options = {"path": item}
            written = str(options["path"])
            resolved = (path.parent / written).resolve()
            if not resolved.exists():
                fail(where, f"{written} doesn't exist ({resolved})", *at, *["path"] * isinstance(item, dict))
                continue
            shown = str(options.get("title") or resolved.name)
            if "/" in shown or "\\" in shown:
                fail(where, f"the title {shown!r} should be a name, not a path", *at, "title")
            explicit = "version" in options or "vary" in options
            said = "version" if "version" in options else "vary"
            version, vary = (value(_version_options, options, f"{where}: {written}", *at, said, default=(None, False))
                             if explicit else (default_version, default_vary))
            if explicit and (version or vary) and _is_assignment(resolved):
                fail(f"{where}: {written}", "an assignment file's versions are its own: give `versions:`, or `version:` "
                     "on a problem, there, not in the course file", *at, said)
            entries.append(Entry(
                folder=folder, path=resolved, written=written, title=shown,
                release=value(_date, options["release"], f"{where}: {written}: release", *at, "release")
                if "release" in options else default_release,
                solutions=value(_solutions, options["solutions"], f"{where}: {written}: solutions", *at, "solutions",
                                default=False) if "solutions" in options else default_solutions,
                exclude=default_exclude + _patterns(options.get("exclude")),
                version=version, vary=vary, offering=offering, explicit=explicit, at=at,
            ))
    return CourseFile(path, title, repo, clone, body.strip(), entries, offering)


# ---------------------------------------------------------------- what goes where


@functools.lru_cache
def _ignoring(patterns: tuple):
    return re.compile("|".join(fnmatch.translate(os.path.normcase(p)) for p in (*IGNORED, *patterns)))


def _ignored(name: str, patterns) -> bool:
    return bool(_ignoring(tuple(map(str, patterns))).match(os.path.normcase(name)))


def _walk(folder: Path, exclude, skip=()) -> List[Path]:
    """Files under `folder`, less ignored names and those in the folders
    `skip`"""
    skip = {os.path.normcase(s) for s in skip}
    found = []
    for above, folders, names in os.walk(folder):
        folders[:] = [f for f in folders if not _ignored(f, exclude)
                      and os.path.normcase(os.path.join(above, f)) not in skip]
        found += [Path(above, name) for name in names if not _ignored(name, exclude)]
    return sorted(found)


def _is_assignment(path: Path) -> bool:
    if path.suffix.lower() != ".md" or not path.is_file():
        return False
    from ..rubric._frontmatter import front_matter_value

    front = split_front_matter(path.read_text(encoding="utf-8"))[0]
    return front_matter_value(front, "problems") is not None


def wanted_version(problem: AssignedProblem | ProblemFolder, entry: Entry) -> Optional[str]:
    """The letter of the version of `problem` an entry publishes, or
    ``None`` for the problem as written

    :raises CourseFileError: if its varied givens can't be read
    """
    from ..problems._vary import VaryError, has_varied_givens

    if entry.version is not None:
        return None if entry.version == "A" else entry.version
    if not entry.vary:
        return None
    try:
        varied = has_varied_givens(problem.folder)
    except VaryError as e:
        raise CourseFileError(f"{entry.written}: {problem.folder.name}'s varied givens: {e}") from None
    return entry.offering if varied else None


def _published_problem(problem, entry: Entry, warnings, versions=None):
    """The problem folder to publish for `problem`: its version's
    (``Versions/C``), the problem itself, or ``None`` when the version
    isn't built"""
    from ..assignments._problem import find_problem
    from ..problems._vary import VERSIONS_FOLDER

    letter = wanted_version(problem, entry)
    if letter is None:
        if entry.explicit and entry.vary:
            warnings.append(f"{entry.written}: {problem.folder.name} has no varied givens, so it's published as "
                            "written")
        return problem
    state = version_state(problem, letter)
    build = f"kilojoule assignments build \"{problem.folder.name}\" --version {letter}"
    if state == "missing":
        warnings.append(f"{entry.written}: version {letter} of {problem.folder.name} isn't built, so it isn't "
                        f"published: {build} (or kilojoule course versions COURSE_FILE --build)")
        return None
    if state == "stale":
        warnings.append(f"{entry.written}: {problem.folder.name} changed since its version {letter} was drawn: "
                        f"build it again ({build})")
    if versions is not None:
        versions[problem.folder.name] = letter
    return find_problem(problem.folder / VERSIONS_FOLDER / letter)


def _problem_files(problem, dest: PurePosixPath, entry: Entry, on, warnings, versions=None) -> Dict[str, Path]:
    """What a problem folder publishes: its ``Student`` folder, and its
    ``Solution`` folder once the solution is released; for a version
    (``version:``, ``vary: offering``), those of ``Versions/<letter>``"""
    from ..assignments._layout import SOLUTION_FOLDER, STUDENT_FOLDER

    problem = _published_problem(problem, entry, warnings, versions)
    if problem is None:
        return {}
    files = {}
    if not problem.student.is_file():
        warnings.append(f"{entry.written}: no student version, {STUDENT_FOLDER}/{problem.student.name}: build the "
                        f"problem first (kilojoule assignments build \"{problem.folder.name}\")")
    else:
        _check_built(problem, entry, warnings)
    student = problem.student.parent
    if student.is_dir():
        for src in _walk(student, entry.exclude):
            files[(dest / STUDENT_FOLDER / src.relative_to(student).as_posix()).as_posix()] = src
    if entry.solutions_released(on):
        handed = problem.solution_files()
        if problem.solution.name not in handed:
            warnings.append(f"{entry.written}: no solution to hand out yet, {SOLUTION_FOLDER}/{problem.solution.name}: "
                            f"build the problem first")
        for missing in (".pdf", ".html"):
            if handed and problem.solution.with_suffix(missing).name not in handed:
                warnings.append(f"{entry.written}: its solution has no {missing[1:].upper()} export yet "
                                f"({problem.solution.with_suffix(missing).name})")
        for src in _walk(problem.solution.parent, entry.exclude) if handed else ():
            files[(dest / SOLUTION_FOLDER / src.relative_to(problem.solution.parent).as_posix()).as_posix()] = src
    return files


def _check_built(problem, entry: Entry, warnings):
    """A warning if the student version was made from another version of
    the solution than the one saved"""
    try:
        meta = json.loads(problem.student.read_bytes().decode("utf-8")).get("metadata", {}).get("kilojoule", {})
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return
    made_from = meta.get("generated_from", {}).get("sha256")
    raw = problem.notebook.read_bytes().decode("utf-8")
    if made_from and made_from != hashlib.sha256(raw.encode("utf-8")).hexdigest():
        warnings.append(f"{entry.written}: the solution changed since its student version was made: build "
                        f"it again (kilojoule assignments build \"{problem.folder.name}\")")


def _entry_files(entry: Entry, on: _dt.date, warnings: List[str], versions=None) -> Dict[str, Path]:
    """Repository path -> source file, for one released entry; `versions`
    gets each problem published as a version, and its letter"""
    from ..assignments._layout import INSTRUCTOR_FOLDER, in_layout
    from ..assignments._problem import find_problem, is_problem

    base = PurePosixPath(entry.folder) if entry.folder != "." else PurePosixPath()
    if is_problem(entry.path):
        return _problem_files(find_problem(entry.path), base / entry.title, entry, on, warnings, versions)
    if _is_assignment(entry.path):
        from ..assignments._dealt import assigned_problem, read_dealt, rubric_items

        title = entry.title if entry.title != entry.path.name else entry.path.stem.removesuffix("-Rubric")
        dest = base / title
        files = {}
        worksheet = entry.path.with_name(f"{entry.path.stem.removesuffix('-Rubric')}-Worksheet.pdf")
        if worksheet.is_file():
            files[(dest / worksheet.name).as_posix()] = worksheet
            page_map = worksheet.with_suffix(".json")  # which pages are whose, to put hand work in the notebooks
            if page_map.is_file():
                files[(dest / f".{page_map.name}").as_posix()] = page_map
        dealt = read_dealt(entry.path)  # copies with different versions or problems: everything dealt
        if dealt is not None and dealt.unique:  # each copy's folder, by its number
            files.pop((dest / worksheet.name).as_posix(), None)  # the first copy's exam
            if dealt.handouts is None:
                warnings.append(f"{entry.written}: every copy is different, and the folders to hand out are named for "
                                "the students, so none are published: hand them out one by one")
                return files
            for number in dealt.hands:
                for src in sorted(p for p in (dealt.handouts / number).rglob("*") if p.is_file()):
                    rel = src.relative_to(dealt.handouts).as_posix()
                    files[(dest / f"Copy {rel}").as_posix()] = src
            return files
        try:
            choices = dealt.choices if dealt is not None else [c for *_, c in rubric_items(entry.path)]
        except (ValueError, OSError) as e:
            warnings.append(f"{entry.written}: its problems aren't published: {e}")
            return files
        for choice in choices:
            problem = assigned_problem(choice)
            if problem is None or not (choice.outputs or in_layout(choice.source)):
                warnings.append(f"{entry.written}: {choice.entry} isn't in a problem folder's layout, so it isn't "
                                "published")
                continue
            place = dest / choice.source.parent.name
            if dealt is not None and choice.varied:
                place = dest / f"Version {choice.version}" / choice.source.parent.name
                if versions is not None:
                    before = versions.get(choice.source.parent.name)
                    versions[choice.source.parent.name] = f"{before}, {choice.version}" if before else choice.version
            files.update(_problem_files(problem, place, entry.as_written(), on, warnings))
        return files
    if entry.path.is_dir():
        # problem folders inside it publish as problems, in their places; the rest as it is
        problems = _inner_problems(entry)
        files = {}
        for src in _walk(entry.path, entry.exclude, skip=problems):
            files[(base / entry.title / src.relative_to(entry.path).as_posix()).as_posix()] = src
        for folder in problems:
            dest = base / entry.title / folder.relative_to(entry.path).as_posix()
            files.update(_problem_files(find_problem(folder), dest, entry, on, warnings, versions))
        return files
    return {(base / entry.title).as_posix(): entry.path}


def _inner_problems(entry: Entry) -> List[Path]:
    """The problem folders inside a folder entry, less versions' folders
    and what it excludes"""
    from ..assignments._layout import INSTRUCTOR_FOLDER
    from ..assignments._problem import is_problem
    from ..problems._vary import VERSIONS_FOLDER

    found = []
    for above, folders, _ in os.walk(entry.path):
        folder = Path(above)
        if INSTRUCTOR_FOLDER in folders and folder != entry.path and is_problem(folder):
            found.append(folder)
            folders.remove(INSTRUCTOR_FOLDER)
        folders[:] = [f for f in folders if f != VERSIONS_FOLDER and not _ignored(f, entry.exclude)]
    return sorted(found)


def _entry_problems(entry: Entry) -> List:
    """The problem folders an entry publishes that can be versions: the
    entry itself, or those inside a folder (an assignment file's versions
    are its own, made when it's built)"""
    from ..assignments._problem import find_problem, is_problem

    if is_problem(entry.path):
        return [find_problem(entry.path)]
    if _is_assignment(entry.path) or not entry.path.is_dir():
        return []
    return [find_problem(folder) for folder in _inner_problems(entry)]


@dataclass
class NeededVersion:
    """A version a course file publishes (:func:`course_versions`)

    :ivar entry: the entry that names it
    :ivar problem: the problem folder
    :ivar letter: the version
    :ivar state: ``"built"``, ``"missing"`` or ``"stale"``
    """

    entry: Entry
    problem: object
    letter: str
    state: str

    def __str__(self):
        what = {"built": "built", "missing": "not built", "stale": "built, but its source changed since"}
        return f"{self.problem.folder.name}: version {self.letter}, {what[self.state]} ({self.entry.written})"


def course_versions(course_file: Path) -> List[NeededVersion]:
    """The versions of problems a course file publishes (``version:``,
    ``vary: offering``), released or not, and whether each is built"""
    course = read_course_file(course_file)
    found, seen = [], set()
    for entry in course.entries:
        for problem in _entry_problems(entry):
            letter = wanted_version(problem, entry)
            if letter is None or (problem.folder, letter) in seen:
                continue
            seen.add((problem.folder, letter))
            found.append(NeededVersion(entry, problem, letter, version_state(problem, letter)))
    return found


# ---------------------------------------------------------------- publishing


@dataclass
class PublishResult:
    """What :func:`publish` did (or, for a dry run, would do), by path in
    the repository

    :ivar clone: the clone written in
    :ivar added: files new to the repository
    :ivar updated: files that changed
    :ivar removed: files no longer published, deleted
    :ivar kept: files left as they are, with why (changed in the clone)
    :ivar waiting: entries not yet released, with their dates
    :ivar solutions_waiting: entries whose solutions aren't yet
    :ivar versions: problems published as a version: name -> letter
    :ivar warnings: anything to check
    :ivar commit: the commit made, if one was
    :ivar written: whether anything was written (``False`` for a dry run)
    """

    clone: Path
    added: List[str] = field(default_factory=list)
    updated: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    kept: Dict[str, str] = field(default_factory=dict)
    waiting: List[str] = field(default_factory=list)
    solutions_waiting: List[str] = field(default_factory=list)
    versions: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    commit: Optional[str] = None
    written: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)

    def report(self) -> str:
        what = "Published" if self.written else "Would publish"
        lines = [f"{what} to {self.clone}: {len(self.added)} added, {len(self.updated)} updated, "
                 f"{len(self.removed)} removed"]
        for label, paths in (("added", self.added), ("updated", self.updated), ("removed", self.removed)):
            lines += [f"  {label}: {p}" for p in paths]
        if self.kept:
            lines.append("Left as they are (changed in the clone; --overwrite replaces them):")
            lines += [f"  {p}: {why}" for p, why in self.kept.items()]
        if self.waiting:
            lines.append("Not released yet:")
            lines += [f"  {w}" for w in self.waiting]
        if self.solutions_waiting:
            lines.append("Solutions not released yet:")
            lines += [f"  {w}" for w in self.solutions_waiting]
        if self.versions:
            lines.append("Versions:")
            lines += [f"  {name}: {letter}" for name, letter in self.versions.items()]
        if self.commit:
            lines.append(f"Committed {self.commit}. Push it when you're ready: git -C \"{self.clone}\" push")
        elif self.written and self.changed:
            lines.append("Not committed.")
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)

    def __str__(self):
        return self.report()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(clone: Path, *args, check=True) -> subprocess.CompletedProcess:
    result = subprocess.run(["git", *args], cwd=clone, capture_output=True, text=True, encoding="utf8",
                            errors="replace")
    if check and result.returncode != 0:
        raise RuntimeError(f"`git {' '.join(args)}` failed in {clone}: {result.stderr.strip() or result.stdout.strip()}")
    return result


# Windows' paths stop at 260 characters unless long paths are turned on, so
# a path this long inside the repository leaves a student 100 for the folder
# they clone into (``C:\\Users\\<name>\\OneDrive - ...\\Documents\\``).
LONG_PATH = 160

_TEXT_SUFFIXES = {".ipynb", ".html", ".md", ".py", ".tex", ".json", ".txt", ".toml", ".csv", ".yml", ".yaml"}


def _home_forms(home: Path) -> List[bytes]:
    """The ways a file can spell the home folder: as written, with forward
    slashes, and JSON-escaped (a notebook's saved output)"""
    text = str(home)
    forms = {text, text.replace("\\", "/"), text.replace("\\", "\\\\"), home.as_posix()}
    return [f.encode("utf-8") for f in forms if len(f) > 3]


def _names_home(rel: str, data: bytes, home: Path) -> bool:
    """Whether a text file names the home folder (a saved output or warning
    that shows the instructor's folders)"""
    if PurePosixPath(rel).suffix.lower() not in _TEXT_SUFFIXES:
        return False
    lower = data.lower()
    return any(form.lower() in lower for form in _home_forms(home))


_already: Dict[tuple, tuple] = {}


def _read(src: Union[Path, bytes], home: Path, rel: str = "") -> tuple:
    """A file's SHA-256, and whether it names the home folder. One whose
    size and time are the same as before isn't read again: an editor asks
    how publishing stands over and over"""
    if isinstance(src, bytes):
        return _sha(src), _names_home(rel, src, home)
    stat = src.stat()
    key = (str(src), stat.st_size, stat.st_mtime_ns, str(home))
    if key not in _already:
        data = src.read_bytes()
        _already[key] = _sha(data), _names_home(rel or src.name, data, home)
    return _already[key]


def _readme(course: CourseFile) -> bytes:
    text = f"# {course.title}\n" + (f"\n{course.body}\n" if course.body else "")
    return text.encode("utf-8")


def publish(course_file: str | Path, on: str | datetime.date | None = None, write: bool = True, commit: bool = True,
            overwrite: bool = False, lock: bool = True, clone: str | Path | None = None) -> PublishResult:
    """Publish a course file's released entries to its repository's local
    clone (see the module's description)

    :param course_file: the course file
    :param on: the date to publish as of (default: today), such as a
        later date to preview what will be released then
    :param write: ``False`` for a dry run, which only reports
    :param commit: commit what changed (never pushed)
    :param overwrite: replace files changed in the clone since they were
        published, and files publishing didn't write
    :param lock: run ``uv lock`` when ``pyproject.toml`` changed or
        ``uv.lock`` is missing (if uv is installed)
    :param clone: publish into this folder instead of the course file's
        clone (to try it out)
    :returns: a :class:`PublishResult`
    :raises CourseFileError: for a course file it can't follow
    """
    course = read_course_file(course_file)
    on = on or _dt.date.today()
    if isinstance(on, str):
        on = _date(on, "on")
    clone = Path(clone).resolve() if clone else course.clone
    result = PublishResult(clone)

    wanted: Dict[str, Union[Path, bytes]] = {"README.md": _readme(course)}
    origin: Dict[str, str] = {}
    for entry in course.entries:
        label = f"{entry.folder}/{entry.title}" if entry.folder != "." else entry.title
        if _is_assignment(entry.path) and entry.title == entry.path.name:
            label = entry.written  # its problems go in a folder named for it: nothing is published under the file's name
        if not entry.released(on):
            result.waiting.append(f"{label} ({entry.release.isoformat()})")
            continue
        if not entry.solutions_released(on) and isinstance(entry.solutions, _dt.date):
            result.solutions_waiting.append(f"{label} ({entry.solutions.isoformat()})")
        for rel, src in _entry_files(entry, on, result.warnings, result.versions).items():
            if rel in wanted and rel in origin and wanted[rel] != src:
                result.warnings.append(f"{rel} comes from both {origin[rel]} and {entry.written}: the last is used")
            wanted[rel] = src
            origin[rel] = entry.written

    manifest_path = clone / MANIFEST
    old = {}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
    if write and not clone.exists():
        clone.mkdir(parents=True)
        if shutil.which("git"):
            _git(clone, "init", "--quiet")
            result.warnings.append(f"{clone} was made and isn't linked to the repository yet: "
                                   f"git -C \"{clone}\" remote add origin {course.repo or '<address>'}")

    published: Dict[str, str] = {}
    home = Path.home()
    naming_home = []
    for rel, src in sorted(wanted.items()):
        digest, names_home = _read(src, home, rel)
        if names_home:
            naming_home.append(rel)
        target = clone / rel
        if target.is_file():
            current = _read(target, home)[0]
            if current == digest:
                published[rel] = digest
                continue
            if not overwrite and (rel not in old or old[rel] != current):
                why = "changed in the clone since it was published" if rel in old else "not written by publishing"
                result.kept[rel] = why
                if rel in old:
                    published[rel] = old[rel]
                continue
            result.updated.append(rel)
        else:
            result.added.append(rel)
        published[rel] = digest
        if write:
            target.parent.mkdir(parents=True, exist_ok=True)
            data = src if isinstance(src, bytes) else src.read_bytes()
            target.write_bytes(data)
            published[rel] = _sha(data)

    too_long = [rel for rel in wanted if len(rel) > LONG_PATH]
    if too_long:
        result.warnings.append(f"{len(too_long)} path(s) are over {LONG_PATH} characters, which Windows may "
                               "refuse in a student's clone (its limit is 260 with the folder they clone into): "
                               "shorten a folder or file name: " + ", ".join(sorted(too_long, key=len)[-3:])
                               + (" and others" if len(too_long) > 3 else ""))
    if naming_home:
        result.warnings.append(f"{len(naming_home)} published file(s) name your home folder ({home}), "
                               "in a saved output or warning, say: run them again from their own folder, "
                               "or remove it: " + ", ".join(naming_home))

    for rel in sorted(set(old) - set(wanted)):
        target = clone / rel
        if not target.is_file():
            continue
        if _sha(target.read_bytes()) != old[rel] and not overwrite:
            result.kept[rel] = "no longer published, but changed in the clone, so not removed"
            continue
        result.removed.append(rel)
        if write:
            target.unlink()
            for parent in target.parents:
                if parent == clone or any(parent.iterdir()):
                    break
                parent.rmdir()

    if write:
        manifest_path.write_text(json.dumps({"generated_by": GENERATED_BY, "course_file": course.file.name,
                                             "files": published}, indent=1) + "\n", encoding="utf-8",
                                 newline="\n")
        result.written = True
        if lock and "pyproject.toml" in wanted and (
                "pyproject.toml" in result.added + result.updated or not (clone / "uv.lock").exists()):
            if shutil.which("uv"):
                done = subprocess.run(["uv", "lock"], cwd=clone, capture_output=True, text=True,
                                      encoding="utf8", errors="replace")
                if done.returncode != 0:
                    result.warnings.append(f"uv lock failed: {done.stderr.strip()}")
            else:
                result.warnings.append("uv isn't installed, so uv.lock wasn't made: run `uv lock` in the clone")
        if commit and (clone / ".git").exists():
            # only what publishing manages, never other files someone left in the clone
            paths = [*published, *result.removed, MANIFEST] + (["uv.lock"] if (clone / "uv.lock").exists() else [])
            added = subprocess.run(["git", "add", "--all", "--pathspec-from-file=-", "--pathspec-file-nul"],
                                   cwd=clone, input="\0".join(paths), capture_output=True, text=True,
                                   encoding="utf8", errors="replace")
            if added.returncode != 0:
                hint = (" (on Windows, `git -C <clone> config core.longpaths true`, or shorter names)"
                        if "too long" in added.stderr.lower() else "")
                result.warnings.append(f"git add failed, so nothing was committed{hint}: {added.stderr.strip()}")
            staged = added.returncode == 0 and _git(clone, "diff", "--cached", "--quiet", check=False).returncode != 0
            if staged:
                message = (f"Publish {on.isoformat()}: {len(result.added)} added, {len(result.updated)} updated, "
                           f"{len(result.removed)} removed\n\nFrom {course.file.name} by kiloJoule.")
                _git(clone, "commit", "--quiet", "-m", message)
                result.commit = _git(clone, "rev-parse", "--short", "HEAD").stdout.strip()
    return result
