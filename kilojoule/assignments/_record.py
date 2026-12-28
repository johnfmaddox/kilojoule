"""What a build was made from, and whether that has changed (roadmap
feature 24, step 5)

A build leaves a small file that lists what it read, with each file's
SHA-256, and what it wrote: ``Instructor/.kilojoule-build.json`` in a
problem folder, ``.<name>-Build.json`` beside an assignment file. From it
:func:`problem_status` and :func:`assignment_status` say how each stands
without building anything, for an editor to show and for
``kilojoule course build`` to build only what's out of date.
Neither file is published.

A folder built before there was a record is judged by its student
version, which names the source it was made from.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from ._layout import INSTRUCTOR_FOLDER, default_checks

if TYPE_CHECKING:
    from ._assignment import AssignmentBuild
    from ._problem import ProblemBuild, ProblemFolder

#: a problem's record, in ``Instructor/``
RECORD = ".kilojoule-build.json"

_known: Dict[Tuple, str] = {}


def sha256(path: str | Path) -> Optional[str]:
    """A file's SHA-256, or ``None`` if it can't be read. One whose size
    and time are the same as before isn't read again."""
    try:
        stat = os.stat(path)
        key = (os.fspath(path), stat.st_size, stat.st_mtime_ns)
        if key not in _known:
            _known[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return _known[key]
    except OSError:
        return None


def _relative(path, folder: Path) -> str:
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # another drive
        return Path(path).as_posix()


def write_record(record: Path, folder: Path, inputs: Dict[Path, Optional[str]], outputs: list[Path | None],
                 warnings: list[str], **more: Any) -> None:
    """Write what a build in `folder` read and wrote

    :param inputs: each file read, with its SHA-256 when it was
    :param outputs: the files written; one that isn't there is left out
    """
    from .. import __version__

    data = {
        "generated_by": "kilojoule.assignments build",
        "kilojoule": __version__,
        "when": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        **more,
        "inputs": {_relative(p, folder): digest for p, digest in inputs.items() if digest},
        "outputs": sorted({_relative(p, folder) for p in outputs if p is not None and Path(p).is_file()}),
        "warnings": [str(w) for w in warnings],
    }
    record.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_record(record: Path) -> Optional[dict]:
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("inputs"), dict) else None


@dataclass
class BuildStatus:
    """How a build stands

    :ivar name: the problem's or the assignment's name
    :ivar path: the problem folder, or the assignment file
    :ivar state: ``"built"``, ``"stale"`` (something it was made from
        changed), ``"missing"`` (not built) or ``"error"`` (it can't be)
    :ivar why: what changed or is missing, on one line
    :ivar when: when it was built, ISO 8601 (``""`` if it isn't known)
    :ivar warnings: what the build said to check
    :ivar version: the version's letter, for one of a problem's
    :ivar files: what there is to open: name -> path
    :ivar problems: an assignment's problems, each a :class:`BuildStatus`
    :ivar versions: a problem's versions made so far, each a :class:`BuildStatus`
    """

    name: str
    path: Path
    state: str
    why: str = ""
    when: str = ""
    warnings: List[str] = field(default_factory=list)
    version: str = ""
    files: Dict[str, Path] = field(default_factory=dict)
    problems: List["BuildStatus"] = field(default_factory=list)
    versions: List["BuildStatus"] = field(default_factory=list)

    @property
    def current(self) -> bool:
        return self.state == "built"

    def __str__(self):
        what = {"built": "built", "stale": "out of date", "missing": "not built", "error": "can't be built"}[self.state]
        return f"{self.name}{f', version {self.version}' if self.version else ''}: {what}" + (f" ({self.why})" if self.why else "")


def _changed(record: dict, folder: Path) -> str:
    """What a record's build read or wrote that isn't as it was"""
    changed = [name for name, digest in record["inputs"].items() if sha256(folder / name) != digest]
    if changed:
        return _some([Path(name).name for name in changed]) + " changed"
    if record.get("skipped"):
        return f"made without {' and '.join(record['skipped'])}"
    gone = [name for name in record.get("outputs", ()) if not (folder / name).is_file()]
    return _some([Path(name).name for name in gone]) + (" is missing" if len(gone) == 1 else " are missing") if gone else ""


def _other_checks(notebook: Path, had: str) -> str:
    """Whether a build that chose the students' checks from the problem's
    ``kind`` (`had`) would now choose others (D207)"""
    try:
        now = default_checks(notebook)
    except ValueError:
        return "its problem.toml can't be read"
    if now == had:
        return ""
    return "it's an exam problem, but students can check its answers" if now == "none" else \
        "it's not only an exam problem now, so students can check its answers"


def _some(names: List[str]) -> str:
    return names[0] if len(names) == 1 else f"{names[0]} and {len(names) - 1} more"


def _present(**files) -> Dict[str, Path]:
    return {name.replace("_", " "): path for name, path in files.items() if path is not None and Path(path).is_file()}


def problem_status(problem: Path, versions: bool = True) -> BuildStatus:
    """How a problem folder's build stands (:func:`~kilojoule.assignments.build_problem`)

    :param problem: the problem folder, one of its generated folders, or
        a notebook in it
    :param versions: look at the versions made in ``Versions/`` too
    :raises ValueError: if it isn't a problem folder
    """
    from ..problems._vary import VERSIONS_FOLDER, version_state
    from ._problem import find_problem

    found = find_problem(problem)
    status = BuildStatus(found.name, found.folder, "missing")
    if found.folder.parent.name == VERSIONS_FOLDER:
        status.version = found.folder.name
        source = find_problem(found.folder.parent.parent)
        state = version_state(source, status.version)
        if state != "built":
            status.state, status.why = state, f"{source.notebook.name} changed since it was drawn" if state == "stale" else ""
    pdf, html = found.solution.with_suffix(".pdf"), found.solution.with_suffix(".html")
    status.files = _present(source=found.notebook, student_version=found.student, worksheet=found.worksheet,
                            solution=found.solution, solution_PDF=pdf, solution_page=html, rubric=found.rubric,
                            answers=found.answers)
    record = read_record(found.instructor / RECORD)
    if record is not None:
        status.when, status.warnings = record.get("when", ""), list(record.get("warnings", ()))
        if status.state != "stale":
            status.why = _changed(record, found.folder)
            had = record.get("checks", "find")  # what every build did before it was recorded
            if not status.why and had != "asked for":
                status.why = _other_checks(found.notebook, had)
            status.state = "stale" if status.why else "built"
    elif found.student.is_file() and status.state != "stale":
        made = _made_from(found.student)
        # an assignment's build makes the student version alone
        if not found.solution.is_file():
            status.why = "only its student version is made"
        elif made and made != _text_sha(found.notebook):
            status.state, status.why = "stale", f"{found.notebook.name} changed"
        else:
            status.state = "built"
    if versions and not status.version:
        folder = found.folder / VERSIONS_FOLDER
        for made in sorted(p for p in folder.iterdir() if (p / found.notebook.name).is_file()) if folder.is_dir() else ():
            status.versions.append(problem_status(made, versions=False))
    return status


def _made_from(student: Path) -> str:
    """The SHA-256 of the source a student version was made from"""
    try:
        meta = json.loads(student.read_bytes().decode("utf-8")).get("metadata", {}).get("kilojoule", {})
        return meta.get("generated_from", {}).get("sha256") or ""
    except (OSError, ValueError, AttributeError):
        return ""


def _text_sha(notebook: Path) -> str:
    return sha256(notebook) or ""  # the student version's is of the same bytes


def problem_record(problem: ProblemFolder, inputs: dict[Path, str], build: ProblemBuild, skipped: list[str] = (),
                   checks: str = "asked for") -> None:
    """Write a problem's record, once it's built (`build`, a
    :class:`~kilojoule.assignments.ProblemBuild`); `skipped` names what
    it was told not to make, and `checks` is what students can check when
    its ``kind`` chose that"""
    folder = problem.folder
    used = dict(inputs)
    for export in (build.student, build.solution):
        for copy in export.files if export is not None else ():
            # each is a copy of the file at the same place in the problem's folder
            rel = Path(copy).resolve().relative_to(folder.resolve())
            source = folder.joinpath(*rel.parts[1:])
            if source.is_file():
                used[source] = sha256(source)
    outputs = [problem.student, problem.solution, build.rubric, *build.exports, *build.markdown,
               build.answers.answers if build.answers is not None else None]
    if build.worksheet is not None and build.worksheet.pdf is not None:
        outputs.append(build.worksheet.pdf)
    write_record(problem.instructor / RECORD, folder, used, outputs, build.warnings, skipped=list(skipped),
                 checks=checks)


# ---------------------------------------------------------------- assignments


def assignment_record_path(manifest: str | Path) -> Path:
    from ._dealt import assignment_name

    manifest = Path(manifest)
    return manifest.with_name(f".{assignment_name(manifest)}-Build.json")


def assignment_record(build: AssignmentBuild, inputs: dict[Path, str], skipped: list[str] = (),
                      checks: dict[Path, str] | None = None) -> None:
    """Write an assignment's record, once it's built (`build`, an
    :class:`~kilojoule.assignments.AssignmentBuild`); `checks` is what
    students can check in each source notebook whose ``kind`` chose that"""
    folder = build.manifest.parent
    students = [p.student.path for p in build.choices or build.problems if p.student is not None]
    outputs = [build.tex, build.pdf, build.map, build.rubric, build.answer_key, *students]
    if build.copies_list is None:  # else they're with the roster, to be moved or deleted
        outputs.append(build.copies_pdf)
        if build.handouts is not None:  # this build's folders, not one left from an earlier build
            outputs += [p for number in build.copies for p in (build.handouts / number).rglob("*")]
    write_record(assignment_record_path(build.manifest), folder, inputs, outputs, build.warnings,
                 skipped=list(skipped), students={_relative(s, folder): sha256(s) for s in students},
                 checks={_relative(n, folder): c for n, c in (checks or {}).items()})


def assignment_files(manifest: str | Path) -> Dict[str, Path]:
    """What an assignment's build makes, that's there to open"""
    from ._dealt import assignment_name

    manifest = Path(manifest)
    named = lambda what: manifest.with_name(f"{assignment_name(manifest)}-{what}.pdf")  # noqa: E731
    return _present(worksheet=named("Worksheet"), numbered_copies=named("Copies"), rubric=named("Rubric"),
                    key=named("Key"))


def assignment_status(manifest: str | Path) -> BuildStatus:
    """How an assignment's build stands, and each of its problems'
    (:func:`~kilojoule.assignments.build_assignment`)"""
    from ._dealt import assignment_name, rubric_items
    from ._layout import in_layout

    manifest = Path(manifest).resolve()
    status = BuildStatus(assignment_name(manifest), manifest, "missing", files=assignment_files(manifest))
    try:
        choices = [c for *_, c in rubric_items(manifest)]
    except (ValueError, OSError, KeyError) as error:
        status.state, status.why = "error", str(error)
        return status
    for choice in choices:
        if choice.source is None:
            continue
        folder = choice.notebook.parent if choice.version != "A" else choice.source
        if not in_layout(choice.source):
            continue  # its student version is all there is to make, with the assignment
        try:
            status.problems.append(problem_status(folder, versions=False))
        except (ValueError, OSError):  # a version not made yet
            status.problems.append(BuildStatus(choice.name, choice.source.parent, "missing", version=choice.version))
    record = read_record(assignment_record_path(manifest))
    folder = manifest.parent
    if record is not None:
        status.when, status.warnings = record.get("when", ""), list(record.get("warnings", ()))
        status.why = _changed(record, folder) or _rebuilt(record, folder) or next(
            (f"{Path(name).stem}: {why}" for name, had in record.get("checks", {}).items()
             if (why := _other_checks(folder / name, had))), "")
        status.state = "stale" if status.why else "built"
    elif manifest.with_name(f"{status.name}-Worksheet.json").is_file():  # built before there was a record
        made = manifest.with_name(f"{status.name}-Worksheet.json").stat().st_mtime
        newer = [p for p in (manifest, *(c.notebook for c in choices if c.source is not None))
                 if p.is_file() and p.stat().st_mtime > made]
        status.state, status.why = ("stale", _some([p.name for p in newer]) + " changed") if newer else ("built", "")
    return status


def assignments_of(problem: ProblemFolder) -> List[Path]:
    """The assignment files that list a problem, in the folders above it
    (three at most)"""
    from ..rubric._frontmatter import front_matter_value, split_front_matter
    from ._dealt import rubric_items

    found = []
    for folder in list(problem.folder.parents)[:3]:
        for file in sorted(folder.glob("*.md")):
            try:
                with open(file, encoding="utf-8") as f:
                    text = f.read() if f.readline().rstrip() == "---" else ""
                if front_matter_value(split_front_matter("---\n" + text)[0], "problems") is None:
                    continue
                if any(c.source == problem.notebook for *_, c in rubric_items(file)):
                    found.append(file)
            except (OSError, ValueError, KeyError):  # its own check says what's wrong with it
                continue
    return found


def _rebuilt(record: dict, folder: Path) -> str:
    """Problems built by themselves after the assignment was: their
    student versions no longer have its pages, or its ``checks:``"""
    again = [name for name, digest in record.get("students", {}).items() if sha256(folder / name) != digest]
    return _some([Path(name).stem for name in again]) + " built again since" if again else ""
