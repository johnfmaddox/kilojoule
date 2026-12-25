r"""Publish a course's files to its students' repository (roadmap feature 21)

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

``python -m kilojoule.course publish ME325-2027sp.md`` copies into a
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
  its worksheet and each problem folder it lists.
- Anything else, a file or a folder, is copied as it is, except that
  problem folders inside a folder publish as problems, in their places.
- ``solutions:`` and ``release:`` at the top are the defaults for every
  entry; ``solutions:`` is ``true``, ``false`` or a date.

Publishing keeps a list of what it wrote, ``.kilojoule-published.json``,
so it removes a file that no longer belongs and never overwrites a file
someone changed in the clone (unless told to).
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Union

from .rubric._frontmatter import split_front_matter

#: the clone's list of the files publishing wrote
MANIFEST = ".kilojoule-published.json"
#: ``generated_by`` in it
GENERATED_BY = "kilojoule.course.publish"
#: never copied from a folder
IGNORED = (".ipynb_checkpoints", "__pycache__", ".git", ".DS_Store", "Thumbs.db", "*.pyc", "*.synctex.gz",
           "*.aux", "*.log", "*.fls", "*.fdb_latexmk", "*.out")
#: entry options
OPTIONS = {"path", "title", "release", "solutions", "exclude"}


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
    """

    folder: str
    path: Path
    written: str
    title: str
    release: Optional[_dt.date] = None
    solutions: Union[bool, _dt.date] = False
    exclude: List[str] = field(default_factory=list)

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
    """

    file: Path
    title: str
    repo: str
    clone: Path
    body: str
    entries: List[Entry]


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


def _folder(key, where: str) -> str:
    text = str(key).strip().replace("\\", "/").strip("/") or "."
    parts = PurePosixPath(text).parts
    if text != "." and (".." in parts or text.startswith("/") or ":" in text):
        raise CourseFileError(f"{where}: the folder {key!r} should be a path inside the repository")
    return "." if text in (".", "") else PurePosixPath(text).as_posix()


def read_course_file(path) -> CourseFile:
    """Read a course file (see the module's description)

    :raises CourseFileError: for anything it can't follow
    """
    path = Path(path).resolve()
    front, body = split_front_matter(path.read_text(encoding="utf-8"))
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
        raise CourseFileError(f"{path.name}: give `repo:` (the repository's address) or `clone:` (the local "
                              "clone to publish into)")
    default_release = _date(data.get("release"), f"{path.name}: release")
    default_solutions = _solutions(data.get("solutions", False), f"{path.name}: solutions")
    default_exclude = list(data.get("exclude") or [])
    contents = data.get("contents")
    if not isinstance(contents, dict) or not contents:
        raise CourseFileError(f"{path.name}: `contents:` should map each folder of the repository to a list of "
                              "what goes in it")
    entries = []
    for key, items in contents.items():
        folder = _folder(key, f"{path.name}: contents")
        if items is None:
            continue
        if not isinstance(items, list):
            items = [items]
        for item in items:
            where = f"{path.name}: contents: {key}"
            if isinstance(item, dict):
                unknown = set(item) - OPTIONS
                if unknown:
                    raise CourseFileError(f"{where}: an entry has {', '.join(sorted(map(str, unknown)))}, which "
                                          f"isn't one of {', '.join(sorted(OPTIONS))}")
                if not item.get("path"):
                    raise CourseFileError(f"{where}: an entry has no `path:`")
                options = item
            else:
                options = {"path": item}
            written = str(options["path"])
            resolved = (path.parent / written).resolve()
            if not resolved.exists():
                raise CourseFileError(f"{where}: {written} doesn't exist ({resolved})")
            name = str(options.get("title") or resolved.name)
            if "/" in name or "\\" in name:
                raise CourseFileError(f"{where}: the title {name!r} should be a name, not a path")
            entries.append(Entry(
                folder=folder, path=resolved, written=written, title=name,
                release=_date(options["release"], f"{where}: {written}: release") if "release" in options
                else default_release,
                solutions=_solutions(options["solutions"], f"{where}: {written}: solutions")
                if "solutions" in options else default_solutions,
                exclude=default_exclude + list(options.get("exclude") or []),
            ))
    return CourseFile(path, title, repo, clone, body.strip(), entries)


# ---------------------------------------------------------------- what goes where


def _ignored(name: str, patterns) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in (*IGNORED, *patterns))


def _walk(folder: Path, exclude, skip=()) -> List[Path]:
    """Files under `folder`, less ignored names and the folders `skip`"""
    found = []
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if any(_ignored(part, exclude) for part in rel.parts) or (rel.parts and rel.parts[0] in skip):
            continue
        if path.is_file():
            found.append(path)
    return found


def _is_assignment(path: Path) -> bool:
    if path.suffix.lower() != ".md" or not path.is_file():
        return False
    from .rubric._frontmatter import front_matter_value

    front = split_front_matter(path.read_text(encoding="utf-8"))[0]
    return front_matter_value(front, "problems") is not None


def _problem_files(problem, dest: PurePosixPath, entry: Entry, on, warnings) -> Dict[str, Path]:
    """What a problem folder publishes: its ``Student`` folder, and its
    ``Solution`` folder once the solution is released"""
    from .assignments._layout import SOLUTION_FOLDER, STUDENT_FOLDER

    files = {}
    if not problem.student.is_file():
        warnings.append(f"{entry.written}: no student version, {STUDENT_FOLDER}/{problem.student.name}: build the "
                        f"problem first (python -m kilojoule.assignments build \"{problem.folder.name}\")")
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
                        f"it again (python -m kilojoule.assignments build \"{problem.folder.name}\")")


def _entry_files(entry: Entry, on: _dt.date, warnings: List[str]) -> Dict[str, Path]:
    """Repository path -> source file, for one released entry"""
    from .assignments._layout import INSTRUCTOR_FOLDER, in_layout
    from .assignments._problem import find_problem, is_problem

    base = PurePosixPath(entry.folder) if entry.folder != "." else PurePosixPath()
    if is_problem(entry.path):
        return _problem_files(find_problem(entry.path), base / entry.title, entry, on, warnings)
    if _is_assignment(entry.path):
        from .rubric._render import problem_entries

        title = entry.title if entry.title != entry.path.name else entry.path.stem.removesuffix("-Rubric")
        dest = base / title
        files = {}
        worksheet = entry.path.with_name(f"{entry.path.stem.removesuffix('-Rubric')}-Worksheet.pdf")
        if worksheet.is_file():
            files[(dest / worksheet.name).as_posix()] = worksheet
        for written in problem_entries(entry.path):
            path = (entry.path.parent / written).resolve()
            try:
                problem = find_problem(path)
                if not in_layout(problem.notebook):
                    raise ValueError("not in the layout")
            except ValueError:
                warnings.append(f"{entry.written}: {written} isn't in a problem folder's layout, so it isn't "
                                "published")
                continue
            files.update(_problem_files(problem, dest / problem.folder.name, entry, on, warnings))
        return files
    if entry.path.is_dir():
        # problem folders inside it publish as problems, in their places; the rest as it is
        problems = sorted({path.parent for path in entry.path.rglob(INSTRUCTOR_FOLDER)
                           if path.is_dir() and is_problem(path.parent)
                           and not any(_ignored(part, entry.exclude)
                                       for part in path.parent.relative_to(entry.path).parts)})
        files = {}
        for src in _walk(entry.path, entry.exclude):
            if not any(src.is_relative_to(folder) for folder in problems):
                files[(base / entry.title / src.relative_to(entry.path).as_posix()).as_posix()] = src
        for folder in problems:
            dest = base / entry.title / folder.relative_to(entry.path).as_posix()
            files.update(_problem_files(find_problem(folder), dest, entry, on, warnings))
        return files
    return {(base / entry.title).as_posix(): entry.path}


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


def _readme(course: CourseFile) -> bytes:
    text = f"# {course.title}\n" + (f"\n{course.body}\n" if course.body else "")
    return text.encode("utf-8")


def publish(course_file, on=None, write=True, commit=True, overwrite=False, lock=True, clone=None) -> PublishResult:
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
        if not entry.released(on):
            result.waiting.append(f"{label} ({entry.release.isoformat()})")
            continue
        if not entry.solutions_released(on) and isinstance(entry.solutions, _dt.date):
            result.solutions_waiting.append(f"{label} ({entry.solutions.isoformat()})")
        for rel, src in _entry_files(entry, on, result.warnings).items():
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
        data = src if isinstance(src, bytes) else src.read_bytes()
        if _names_home(rel, data, home):
            naming_home.append(rel)
        digest = _sha(data)
        target = clone / rel
        if target.is_file():
            current = _sha(target.read_bytes())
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
            target.write_bytes(data)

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
