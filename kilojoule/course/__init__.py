r"""Keep a copy of a course's files up to date

A course hands out its files as a git repository that students clone once.
Students then run and edit those files in place, so a plain ``git pull`` of
the instructor's later changes can stop with an error, or ask them to merge.
:func:`update` brings the copy up to date without either::

    kilojoule course update          # in the course folder
    uv run kilojoule course update   # in a uv-managed course folder

or, in a notebook::

    from kilojoule.course import update
    update()

What it does:

- A file the student changed that the instructor did not stays as the
  student left it.
- A file the instructor changed that the student did not is updated.
- A file both changed is updated, and the student's version is kept beside
  it, as ``name (mine).ipynb`` (``name (mine 2).ipynb`` if that exists).
  The same goes for a file the student created where the instructor has now
  added one with the same name.
- A file the student deleted and the instructor changed comes back.
- Commits the student made are undone into changes in the files, so nothing
  in them is lost, and those files are then treated as above.

Nothing the student wrote is ever overwritten or deleted. git must be
installed: the course folder is a git repository, cloned with it.

The instructor fills that repository from a course file, which lists what
students get and when (see :func:`publish` and docs/course-files.md)::

    kilojoule course build ME325-2027sp.md
    kilojoule course publish ME325-2027sp.md
    kilojoule course publish ME325-2027sp.md --dry-run --on 2027-03-01
    kilojoule course versions ME325-2027sp.md --build
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._publish import CourseFile, NeededVersion

logger = logging.getLogger(__name__)

__all__ = ["update", "status", "UpdateResult", "CourseUpdateError", "publish", "build", "read_course_file"]

# files whose change means the course's software changed
_ENVIRONMENT_FILES = ("pyproject.toml", "uv.lock", "requirements.txt")


class CourseUpdateError(RuntimeError):
    """The course folder couldn't be updated; the message says why and what to do."""


@dataclass
class UpdateResult:
    """What :func:`update` did, by path relative to the course folder."""

    updated: list = field(default_factory=list)   # files the instructor changed
    kept: dict = field(default_factory=dict)      # file -> the copy of the student's version
    restored: list = field(default_factory=list)  # files the student had deleted
    uncommitted: int = 0                          # student commits turned back into file changes
    environment_changed: bool = False             # pyproject.toml, uv.lock or requirements.txt

    @property
    def up_to_date(self) -> bool:
        return not (self.updated or self.kept or self.restored)

    def __str__(self):
        if self.up_to_date:
            return "The course files are already up to date."
        lines = [f"Updated {len(self.updated)} file(s)."]
        if self.kept:
            lines.append("You had changed these too, so your versions were kept beside the new ones:")
            lines += [f"  {new}  (yours: {mine})" for new, mine in self.kept.items()]
        if self.restored:
            lines.append("These files you had deleted were updated, so they are back:")
            lines += [f"  {p}" for p in self.restored]
        if self.uncommitted:
            lines.append(f"Your {self.uncommitted} commit(s) are now changes in your files; nothing was lost.")
        if self.environment_changed:
            lines.append("The course's software changed. Run `uv sync` in the course folder, "
                         "then restart any running notebooks (Restart Kernel).")
        return "\n".join(lines)


def _git(root, *args, check=True):
    try:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                           encoding="utf8", errors="replace")
    except FileNotFoundError:
        raise CourseUpdateError(
            "git isn't installed, or isn't on the PATH. Install it (see the course's setup guide) "
            "and try again.") from None
    logger.debug("git %s -> %s\n%s%s", " ".join(args), r.returncode, r.stdout, r.stderr)
    if check and r.returncode != 0:
        raise CourseUpdateError(f"`git {' '.join(args)}` failed:\n{r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def _paths(output):
    """Paths from git output separated by NUL bytes."""
    return [p for p in output.split("\0") if p]


def _mine(path):
    """A free name for the student's copy of `path`: "name (mine).ext"."""
    n = 1
    while True:
        tag = "mine" if n == 1 else f"mine {n}"
        candidate = path.with_name(f"{path.stem} ({tag}){path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def status(path: str | Path = ".") -> dict | None:
    """How a course folder stands, as of the last time it was updated

    Nothing is fetched, so it's quick enough for an editor to show.

    For a course's files in the folder ``ME325-2027sp``::

        from kilojoule.course import status
        now = status("ME325-2027sp")
        now["behind"], now["ahead"]    # (0, 0): nothing of the instructor's is missing, and nothing is committed here
        now["fetched"] is None         # True if update() has never been run in it

    :param path: the course folder, or any folder inside it
    :returns: ``None`` if the folder isn't a copy of a course's files.
        Otherwise a dict: ``root``, the course folder; ``behind``, how many
        of the instructor's changes it doesn't have yet, as of the last
        update; ``ahead``, how many changes were committed in it; and
        ``fetched``, when it was last updated, in seconds since 1970
        (``None`` for never)
    """
    try:
        root = Path(_git(Path(path).resolve(), "rev-parse", "--show-toplevel").strip())
        ahead, behind = map(int, _git(root, "rev-list", "--left-right", "--count", "HEAD...@{u}").split())
        fetched = root / _git(root, "rev-parse", "--git-path", "FETCH_HEAD").strip()
    except (CourseUpdateError, OSError):
        return None
    return {"root": str(root), "behind": behind, "ahead": ahead, "fetched": fetched.stat().st_mtime if fetched.exists() else None}


def update(path: str | Path = ".", *, quiet: bool = False) -> UpdateResult:
    """Bring a course folder up to date with the instructor's copy,
    keeping every change you made

    A file you changed and the instructor didn't stays as you left it. A
    file you both changed is updated, and your version is kept beside it.

    In a notebook anywhere in the course folder::

        from kilojoule.course import update
        done = update()    # prints how many files it updated, and which of yours it kept beside the new ones
        done.updated       # the files the instructor changed, such as 'Homework/HW 3/HW 3-Worksheet.pdf'
        done.kept          # for each file you had changed too, the copy of yours: 'name (mine).ipynb'

    :param path: the course folder, or any folder inside it
    :param quiet: ``True`` doesn't print the summary
    :returns: what it did, file by file
    :raises CourseUpdateError: when git is missing, the folder isn't a
        copy of a course's files, or the instructor's copy can't be reached
    """
    start = Path(path).resolve()
    if not start.exists():
        raise CourseUpdateError(f"{start} doesn't exist.")
    try:
        root = Path(_git(start, "rev-parse", "--show-toplevel").strip())
    except CourseUpdateError:
        raise CourseUpdateError(
            f"{start} isn't inside a course folder cloned with git. Open the course folder and try again."
        ) from None
    upstream = _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False).strip()
    if not upstream or upstream.startswith("fatal"):
        raise CourseUpdateError("This folder isn't linked to the instructor's copy (it has no upstream branch).")
    _git(root, "fetch", "--quiet")
    result = UpdateResult()

    # commits the student made: turn them back into changes in the files
    ahead = int(_git(root, "rev-list", "--count", f"{upstream}..HEAD").strip() or 0)
    if ahead:
        base = _git(root, "merge-base", "HEAD", upstream).strip()
        _git(root, "reset", "--quiet", "--mixed", base)
        result.uncommitted = ahead

    changed = set(_paths(_git(root, "diff", "--name-only", "--no-renames", "-z", "HEAD", upstream)))
    if not changed:
        if not quiet:
            print(result)
        return result

    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames")
    local = {}
    for entry in _paths(status):
        code, p = entry[:2], entry[3:]
        local[p] = code
    for p in sorted(changed & set(local)):
        code = local[p]
        file = root / p
        if "D" in code and not file.exists():
            _git(root, "checkout", "--quiet", "HEAD", "--", p, check=False)  # deleted: let it come back
            result.restored.append(p)
            continue
        copy = _mine(file)
        shutil.copy2(file, copy)
        result.kept[p] = copy.relative_to(root).as_posix()
        if code == "??":
            file.unlink()  # untracked, where the instructor now adds a file of that name
        else:
            _git(root, "reset", "--quiet", "--", p, check=False)  # unstage, if staged
            _git(root, "checkout", "--quiet", "HEAD", "--", p, check=False)
    _git(root, "merge", "--ff-only", "--quiet", upstream)
    result.updated = sorted(changed)
    result.environment_changed = any(Path(p).name in _ENVIRONMENT_FILES for p in changed)
    if not quiet:
        print(result)
    return result


def publish(course_file: str | Path, on: Any = None, write: bool = True, commit: bool = True,
            overwrite: bool = False, lock: bool = True, clone: str | Path | None = None) -> Any:
    """Publish what a course file lists to the students' repository: into
    a local copy of it, committed and not pushed

    To see what a date would hand out, and then to publish as of today::

        from kilojoule.course import publish
        result = publish("ME325-2027sp.md", on="2027-02-08", write=False)
        print(result.report())    # the files it would add, update and remove, and what isn't released yet
        result = publish("ME325-2027sp.md")
        result.commit             # the commit it made in the local copy, for you to push

    :param course_file: the course file, Markdown with front matter
    :param on: the date to publish as of (default: today)
    :param write: ``False`` only reports what it would do
    :param commit: ``False`` writes the files without committing them
    :param overwrite: ``True`` replaces files that were changed in the
        copy since they were published, and files publishing didn't write
    :param lock: ``False`` doesn't run ``uv lock`` when ``pyproject.toml``
        changed
    :param clone: a folder to publish into, in place of the course file's
        own copy, to try it out
    :returns: what it wrote, what it left alone, and what to check before
        pushing
    """
    from ._publish import publish as _publish

    return _publish(course_file, on=on, write=write, commit=commit, overwrite=overwrite, lock=lock, clone=clone)


def build(course_file: str | Path, everything: bool = False, quiet: bool = False, **build_options: Any) -> list:
    """Build what a course file publishes that isn't built yet, or whose
    files have changed: problems, versions and assignments

    Run and save the notebooks first, since a build uses their saved
    outputs::

        from kilojoule.course import build
        done = build("ME325-2027sp.md")    # prints each thing it builds, and why it was out of date
        len(done)                          # how many it built: 0 when everything was up to date
        build("ME325-2027sp.md", pdf=False, exports=False)    # without the PDFs, which are the slow part

    :param course_file: the course file
    :param everything: ``True`` builds what's up to date too
    :param quiet: ``True`` doesn't print what each gave
    :param **build_options: options for each build: ``pdf=``, ``exports=``
    :returns: for each thing it built, the item, how it stood before, and
        the build or the error it stopped with
    """
    from ._build import build_course, course_items

    if not quiet:
        total = len(course_items(read_course_file(course_file)))
        print(f"{Path(course_file).name}: {total} problems and assignments", flush=True)
    done = []
    for item, before, made in build_course(course_file, everything=everything, **build_options):
        done.append((item, before, made))
        if quiet:
            continue
        print(f"\n{before}", flush=True)
        if isinstance(made, Exception):
            print(f"  not built: {made}", flush=True)
            continue
        for warning in made.warnings:
            print(f"  check: {warning}", flush=True)
        print("  now built", flush=True)
    return done


def _build_main(argv):
    import argparse

    from ._build import course_builds
    from ._publish import CourseFileError

    parser = argparse.ArgumentParser(prog="kilojoule course build",
                                     description="Build what a course file publishes that isn't built or is out of "
                                                 "date: problems, versions and assignments, released or not.")
    parser.add_argument("course_file", type=Path, metavar="COURSE_FILE")
    parser.add_argument("--dry-run", action="store_true", help="list what's out of date, build nothing")
    parser.add_argument("--all", action="store_true", help="build what's up to date too")
    parser.add_argument("--no-pdf", action="store_true", help="skip the worksheets' PDFs")
    parser.add_argument("--no-exports", action="store_true", help="skip the solutions' PDF and HTML")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        if args.dry_run:
            found = course_builds(args.course_file)
            due = [status for _, status in found if args.all or not status.current]
            for status in due:
                print(status)
            print(f"{len(due)} of {len(found)} to build")
            return 0
        done = build(args.course_file, everything=args.all, pdf=not args.no_pdf, exports=not args.no_exports)
    except (CourseFileError, ImportError, OSError, ValueError) as e:
        print(f"{args.course_file}: {e}", file=sys.stderr)
        return 1
    failed = [str(item.name) for item, _, made in done if isinstance(made, Exception)]
    if not done:
        print("Everything is up to date.")
    else:
        print(f"\n{len(done) - len(failed)} built" + (f", {len(failed)} not: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def versions(course_file: Path, build: bool = False, **build_options: Any) -> tuple[list[NeededVersion], list[tuple]]:
    """The versions of problems a course file publishes (``version:``,
    ``vary: offering``), and whether each is
    built; with `build`, build those that aren't or whose source changed
    (:func:`~kilojoule.assignments.build_problem` with `build_options`)

    :returns: ``(needed, built)``: each
        :class:`~kilojoule.course._publish.NeededVersion`, and for each
        one built, ``(needed, ProblemBuild or the error)``
    """
    from ._publish import course_versions

    needed = course_versions(course_file)
    built = []
    if build:
        from ..assignments import build_problem

        for item in needed:
            if item.state == "built":
                continue
            try:
                built.append((item, build_problem(item.problem.folder, version=item.letter, **build_options)))
            except (ValueError, RuntimeError, OSError) as e:
                built.append((item, e))
    return needed, built


def _versions_main(argv):
    import argparse

    from ._publish import CourseFileError

    parser = argparse.ArgumentParser(prog="kilojoule course versions",
                                     description="List the versions of problems a course file publishes "
                                                 "(version:, vary: offering), and build them.")
    parser.add_argument("course_file", type=Path, metavar="COURSE_FILE")
    parser.add_argument("--build", action="store_true", help="build those not built, or whose source changed")
    parser.add_argument("--no-pdf", action="store_true", help="with --build: skip the worksheets' PDFs")
    parser.add_argument("--no-exports", action="store_true",
                        help="with --build: skip the solutions' PDF and HTML")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        needed, built = versions(args.course_file, build=args.build, pdf=not args.no_pdf,
                                 exports=not args.no_exports)
    except (CourseFileError, ImportError, OSError, ValueError) as e:
        print(f"{args.course_file}: {e}", file=sys.stderr)
        return 1
    if not needed:
        print("The course file publishes no versions (version:, vary: offering).")
        return 0
    for item in needed:
        print(item)
    failed = 0
    for item, outcome in built:
        if isinstance(outcome, Exception):
            failed += 1
            print(f"{item.problem.folder.name}: version {item.letter} not built: {outcome}")
        else:
            print(outcome.report())
    waiting = [i for i in needed if i.state != "built"] if not args.build else []
    if waiting:
        print("Build them with --build.")
    return 1 if failed or waiting else 0


def read_course_file(path: Path) -> CourseFile:
    """Read a course file: what it lists, and where it publishes to"""
    from ._publish import read_course_file as _read

    return _read(path)


def _publish_main(argv):
    import argparse

    from ._publish import CourseFileError

    parser = argparse.ArgumentParser(prog="kilojoule course publish",
                                     description="Publish what a course file lists to the students' repository "
                                                 "(a local clone; committed, not pushed).")
    parser.add_argument("course_file", type=Path, metavar="COURSE_FILE")
    parser.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    parser.add_argument("--on", metavar="DATE", help="publish as of this date (default: today), e.g. 2027-03-01")
    parser.add_argument("--no-commit", action="store_true", help="write the files but don't commit")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace files changed in the clone, and files publishing didn't write")
    parser.add_argument("--no-lock", action="store_true", help="don't run uv lock")
    parser.add_argument("--to", type=Path, metavar="FOLDER",
                        help="publish into this folder instead of the course file's clone (to try it out)")
    args = parser.parse_args(argv)
    try:
        result = publish(args.course_file, on=args.on, write=not args.dry_run, commit=not args.no_commit,
                         overwrite=args.overwrite, lock=not args.no_lock, clone=args.to)
    except (CourseFileError, ImportError, OSError, RuntimeError) as e:
        print(f"{args.course_file}: not published: {e}", file=sys.stderr)
        return 1
    if hasattr(sys.stdout, "reconfigure"):  # a Windows console can't show every file name
        sys.stdout.reconfigure(errors="replace")
    print(result.report())
    return 0


def _update_main(argv):
    import argparse

    parser = argparse.ArgumentParser(prog="kilojoule course update",
                                     description="Bring a cloned course folder up to date with the instructor's "
                                                 "copy. Nothing you wrote is overwritten or deleted.")
    parser.add_argument("folder", nargs="?", default=".", metavar="FOLDER",
                        help="the course folder, or one inside it (default: this one)")
    args = parser.parse_args(argv)
    try:
        update(args.folder)
    except CourseUpdateError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


_USAGE = """\
usage: kilojoule course {update,build,publish,versions} ...

A course's files: a student's copy kept up to date, and what its instructor publishes.

  update [FOLDER]        bring a cloned course folder up to date, keeping your work
  build COURSE_FILE      build what a course file publishes that isn't built or is out of date
  publish COURSE_FILE    publish what a course file lists to the students' repository
  versions COURSE_FILE   list the versions of problems a course file publishes, and build them

What one takes: kilojoule course update --help
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    steps = {"update": _update_main, "build": _build_main, "publish": _publish_main, "versions": _versions_main}
    if argv and argv[0] in steps:
        return steps[argv[0]](argv[1:])
    asked = argv[:1] in (["-h"], ["--help"])
    print(_USAGE, end="", file=sys.stdout if asked else sys.stderr)
    return 0 if asked else 2

