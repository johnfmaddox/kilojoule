"""Building what a course file publishes (roadmap feature 24, step 5)

Publishing copies what's built and warns about what isn't. These look
through everything a course file lists, released or not: how each
problem's, version's and assignment's build stands, and build those that
aren't built or whose files changed since::

    kilojoule course build ME325-2027sp.md --dry-run   # list them
    kilojoule course build ME325-2027sp.md
"""

from __future__ import annotations

import datetime as _dt
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple, TYPE_CHECKING

from ._publish import (MANIFEST, CourseFile, Entry, _entry_problems, _git, _is_assignment, publish, read_course_file,
                              wanted_version)

if TYPE_CHECKING:
    import datetime
    from ..assignments._problem import ProblemBuild
    from ..assignments._record import BuildStatus


@dataclass
class CourseItem:
    """Something a course file publishes that's built

    :ivar entry: the entry it's from
    :ivar path: the problem folder, or the assignment file
    :ivar name: its name
    :ivar version: the version's letter, or ``""``
    :ivar assignment: whether it's an assignment
    """

    entry: Entry
    path: Path
    name: str
    version: str = ""
    assignment: bool = False

    def status(self) -> BuildStatus:
        """How its build stands now, a :class:`~kilojoule.assignments.BuildStatus`"""
        from ..assignments import BuildStatus, assignment_status, problem_status
        from ..problems._vary import VERSIONS_FOLDER

        if self.assignment:
            return assignment_status(self.path)
        if not self.version:
            return problem_status(self.path, versions=False)
        try:
            return problem_status(self.path / VERSIONS_FOLDER / self.version, versions=False)
        except ValueError:
            return BuildStatus(self.name, self.path, "missing", version=self.version)

    def build(self, **options: Any) -> ProblemBuild:
        """Build it, and return its report's object"""
        from ..assignments import build_assignment, build_problem

        if self.assignment:
            return build_assignment(self.path, pdf=options.get("pdf", True))
        return build_problem(self.path, version=self.version or None, **options)


def find_course_files(folder: str | Path, below: int = 2) -> List[Path]:
    """The course files (Markdown with ``contents:``) in a folder, in
    those above it, and up to `below` folders down, nearest first"""
    from ._check import kind

    def among(files):
        for file in sorted(files):
            try:
                with open(file, encoding="utf-8") as f:
                    if f.readline().rstrip() == "---" and kind("---\n" + f.read()) == "course":
                        yield file
            except (OSError, ValueError):
                continue

    folder = Path(folder).resolve()
    found = [file for above in (folder, *folder.parents) for file in among(above.glob("*.md"))]
    down = [folder]
    for _ in range(below):
        inside = []
        for here in down:
            try:
                inside += [p for p in here.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
                           and p.name != "node_modules" and not (p / MANIFEST).is_file()]
            except OSError:
                continue
        down = inside
        found += [file for here in down for file in among(here.glob("*.md"))]
    return found


def course_items(course: CourseFile) -> List[CourseItem]:
    """What a course file publishes that's built, each once. An
    assignment comes after its problems, which are built for their
    solutions unless those are never handed out"""
    found, seen = [], set()

    def add(item):
        key = (item.path, item.version)
        if key not in seen:
            seen.add(key)
            found.append(item)

    for entry in course.entries:
        if _is_assignment(entry.path):
            for problem, letter in _assignment_problems(entry) if entry.solutions else ():
                add(CourseItem(entry, problem.folder, problem.name, letter))
            add(CourseItem(entry, entry.path, entry.path.stem.removesuffix("-Rubric"), assignment=True))
            continue
        for problem in _entry_problems(entry):
            add(CourseItem(entry, problem.folder, problem.name, wanted_version(problem, entry) or ""))
    return found


def _assignment_problems(entry: Entry) -> List[Tuple[object, str]]:
    from ..assignments import find_problem, in_layout
    from ..assignments._dealt import rubric_items

    try:
        choices = [c for *_, c in rubric_items(entry.path)]
    except (ValueError, OSError, KeyError):  # the assignment's own status says so
        return []
    return [(find_problem(c.source), "" if c.version == "A" else c.version)
            for c in choices if c.source is not None and in_layout(c.source)]


def build_course(course_file: Path, everything: bool = False,
                 **options: Any) -> Iterator[Tuple[CourseItem, object, Optional[object]]]:
    """Build what a course file publishes that isn't built or is out of
    date, one at a time

    :param course_file: the course file
    :param everything: build what's up to date too
    :param options: for :func:`~kilojoule.assignments.build_problem`:
        ``pdf``, ``exports``
    :returns: for each it built, ``(item, its status before, what the
        build returned or the error it stopped with)``
    """
    for item in course_items(read_course_file(course_file)):
        status = item.status()  # now: its problems may just have been built
        if status.current and not everything:
            continue
        try:
            made = item.build(**options)
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            made = error
        yield item, status, made


# ---------------------------------------------------------------- how it stands


def course_builds(course_file: str | Path) -> List[Tuple[CourseItem, object]]:
    """``(item, status)`` for each thing a course file publishes that's built"""
    return [(item, item.status()) for item in course_items(read_course_file(course_file))]


@dataclass
class CloneStatus:
    """How the students' repository's local clone stands

    :ivar folder: the clone
    :ivar exists: whether it's there, as a git repository
    :ivar remote: the address it pushes to, or ``""``
    :ivar branch: the branch checked out
    :ivar ahead: commits not pushed yet; ``None`` if the branch was never pushed
    :ivar empty: nothing was ever committed in it
    :ivar behind: commits on the remote, when it was last asked, that aren't here
    :ivar git: whether git is installed
    """

    folder: Path
    exists: bool = False
    remote: str = ""
    branch: str = ""
    ahead: Optional[int] = None
    behind: int = 0
    empty: bool = False
    git: bool = True


def clone_status(clone: Path) -> CloneStatus:
    """How a clone stands, with nothing fetched"""
    status = CloneStatus(clone, git=bool(shutil.which("git")))
    if not status.git or not (clone / ".git").exists():
        return status
    status.exists = True
    status.branch = _git(clone, "branch", "--show-current", check=False).stdout.strip()
    status.remote = _git(clone, "remote", "get-url", "--push", "origin", check=False).stdout.strip()
    status.empty = _git(clone, "rev-parse", "--verify", "--quiet", "HEAD", check=False).returncode != 0
    counted = _git(clone, "rev-list", "--left-right", "--count", "HEAD...@{u}", check=False)
    if counted.returncode == 0:
        status.ahead, status.behind = map(int, counted.stdout.split())
    return status


def course_status(course_file: str | Path, on: datetime.date | None = None, clone: str | Path | None = None) -> dict:
    """How a course file's publishing stands, for an editor to show:
    ``publish``, a dry run's :class:`~kilojoule.course._publish.PublishResult`;
    ``clone``, a :class:`CloneStatus`; ``coming``, what's released later,
    each ``(date, what, entry)``, soonest first"""
    course = read_course_file(course_file)
    on = on or _dt.date.today()
    coming = []
    for entry in course.entries:
        if entry.release is not None and entry.release > on:
            coming.append((entry.release, "files", entry))
        if isinstance(entry.solutions, _dt.date) and entry.solutions > on:
            coming.append((entry.solutions, "solutions", entry))
    result = publish(course_file, on=on, write=False, clone=clone)
    return {"course": course, "publish": result, "clone": clone_status(result.clone),
            "coming": sorted(coming, key=lambda c: (c[0], c[2].folder, c[2].title))}
