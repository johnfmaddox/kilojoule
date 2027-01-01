"""The grading folder: ``grading.toml``, where things are in it, and the
steps that work on it"""

from __future__ import annotations

import datetime as _dt
import functools
import glob
import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, TYPE_CHECKING
from collections.abc import Callable, Collection

from ..assignments._dealt import Choice, Dealt, Hand, map_path, read_dealt, rubric_items
from ..assignments._record import sha256

if TYPE_CHECKING:
    from ..assignments._problem import ProblemFolder
    from ..settings import _Notes

GRADING_FILE = "grading.toml"
#: what each step made, and from what
RECORD = ".kilojoule-grading.json"
#: where a student's notebooks are, unless ``notebooks`` says
NOTEBOOKS = "Submissions/{student}/*{problem}*.ipynb"
KEYS = ("assignment", "students", "notebooks", "scans", "stack", "timeout")

SORTED, CHECKS, COMBINED = "Sorted", "Checks", "Combined"
PACKETS, MARKED = "Packets", "Packets_Marked"
SCORES, CODES, KEY, TOTALS = "Scores.xlsx", "Codes.csv", "Scores-Key.pdf", "Totals.csv"
RUBRICS, RETURN = "Rubrics_Graded", "Return"
NAMED_TOTALS, NAMED_RETURN = "Totals-Names.csv", "Return_Named"


class GradingError(ValueError):
    """A step that can't be done yet, or a grading.toml that can't be followed"""


@dataclass
class Done:
    """What a step did

    :ivar said: a line or two about it
    :ivar warnings: what to check
    """

    said: str
    warnings: List[str] = field(default_factory=list)

    def report(self) -> str:
        return "\n".join([self.said, *(["Check:"] if self.warnings else []), *(f"  - {w}" for w in self.warnings)])


def find_grading(folder: str | Path) -> Optional[Path]:
    """The ``grading.toml`` in a folder, or the nearest one above it"""
    folder = Path(folder).resolve()
    return next((d / GRADING_FILE for d in (folder, *folder.parents) if (d / GRADING_FILE).is_file()), None)


def find_gradings(folder: str | Path, below: int = 2) -> List[Path]:
    """The ``grading.toml`` files in a folder, above it, and up to `below`
    folders down, nearest first"""
    folder = Path(folder).resolve()
    found = [d / GRADING_FILE for d in (folder, *folder.parents) if (d / GRADING_FILE).is_file()]
    for depth in range(1, below + 1):
        found += sorted(p for p in folder.glob("*/" * depth + GRADING_FILE)
                        if not any(part.startswith(".") for part in p.relative_to(folder).parts))
    return found


def _assignment_problem(path: Path) -> str:
    """What's wrong with ``assignment``, or ``""``"""
    from ..assignments._problem import find_problem
    from ..rubric._frontmatter import split_front_matter
    from ..rubric._render import is_assignment

    if not path.exists():
        return f"{path} doesn't exist"
    if path.suffix.lower() == ".md":
        if is_assignment(split_front_matter(path.read_text(encoding="utf-8"))[0]):
            return ""
        return f"{path.name} isn't an assignment file: it has no problems:"
    try:
        find_problem(path)
    except ValueError as error:
        return f"It should be an assignment file, or a problem's folder or notebook. {error}"
    return ""


def check_grading(data: dict, path: Path, note: Callable | _Notes) -> None:
    """Note what's wrong with a ``grading.toml``: ``note(message, *keys)``"""
    for key in data:
        if key not in KEYS:
            import difflib

            close = difflib.get_close_matches(key, KEYS, n=1)
            note(f"There's no setting {key!r} here." + (f" Did you mean {close[0]!r}?" if close else ""), key, part="key")
    here = path.parent
    if not isinstance(data.get("assignment"), str) or not data["assignment"].strip():
        note("assignment is what's graded here: the path of an assignment file, or of a problem's folder", "assignment")
    else:
        wrong = _assignment_problem(here / Path(os.path.expanduser(data["assignment"])))
        if wrong:
            note(wrong, "assignment")
    for key in ("students", "scans"):
        value = data.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            note(f"{key} is a path", key)
        elif key == "students" and not (here / Path(os.path.expanduser(value))).is_file():
            note(f"There's no file {value}. A path is relative to this file.", key, severity="warning")
    notebooks = data.get("notebooks")
    if notebooks not in (None, False):
        if not isinstance(notebooks, str):
            note("notebooks is a pattern, or false if there aren't any", "notebooks")
        elif "{student}" not in notebooks:
            note("notebooks needs {student} in it, where the student's name goes", "notebooks")
        elif not notebooks.endswith(".ipynb"):
            note("notebooks should end in .ipynb", "notebooks")
    if not isinstance(data.get("stack", False), bool):
        note("stack is true or false", "stack")
    timeout = data.get("timeout", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
        note("timeout is a number of seconds", "timeout")


def read_grading(path: str | Path) -> "Grading":
    """The grading folder of a ``grading.toml``, or of a folder with one in
    it or above it

    :raises GradingError: if there's none, or it can't be followed
    """
    path = Path(path)
    if path.name != GRADING_FILE:
        found = find_grading(path)
        if found is None:
            raise GradingError(f"There's no {GRADING_FILE} in {path.resolve()}, or above it: make one with "
                               "kilojoule grading new ASSIGNMENT")
        path = found
    path = path.resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise GradingError(f"{path.name}: {error}") from None
    errors = []

    def note(message, *at, severity="error", part="value"):
        if severity == "error":
            errors.append(f"{at[0]}: {message}" if at else message)

    check_grading(data, path, note)
    if errors:
        raise GradingError(f"{path.name}: " + "; ".join(errors))
    here = path.parent
    given = lambda key: here / Path(os.path.expanduser(data[key])) if data.get(key) else None  # noqa: E731
    notebooks = data.get("notebooks", NOTEBOOKS)
    return Grading(here, given("assignment").resolve(), given("students"), notebooks or None,
                   given("scans") or here / "Scans", bool(data.get("stack")), int(data.get("timeout", 60)))


TEMPLATE = """\
# What's graded in this folder (kilojoule grading).
# It holds student records: keep it out of the course's files and of any repository.

assignment = {assignment}
{students}students = {roster}    # their names, one a line, or a CSV file with a name column

# where each student's notebooks are ({{student}} is their name, {{problem}} the problem's)
# notebooks = "{notebooks}"
# notebooks = false              # there aren't any: it was all on paper

# scans = "Scans"                # the folder the scanned worksheets are in
# stack = true                   # a scan holds several students' worksheets
# timeout = 60                   # seconds a notebook's cell may take when it's checked
"""


def new_grading(assignment: str | Path, folder: str | Path = ".", students: str | Path | None = None) -> Path:
    """Start a folder to grade an assignment in, by writing its
    ``grading.toml``

    For homework 3, graded in a folder ``HW 3`` that's kept with the
    class's records, apart from the course's files::

        from kilojoule.grading import new_grading
        made = new_grading("../ME325/Homework/HW 3/HW 3.md", "HW 3", students="Roster.csv")
        print(made.read_text())    # HW 3/grading.toml: the assignment, the class list, and where the scans go

    :param assignment: the assignment's file, or a problem's folder
    :param folder: the folder to grade in, which is made if it isn't
        there
    :param students: the class list, if there's one already (default:
        ``Roster.csv``, if the folder or the one above it has one)
    :returns: the ``grading.toml`` it wrote
    :raises GradingError: if the folder has one already, or the assignment
        can't be read
    """
    folder, assignment = Path(folder).resolve(), Path(assignment).resolve()
    wrong = _assignment_problem(assignment)
    if wrong:
        raise GradingError(wrong)
    path = folder / GRADING_FILE
    if path.exists():
        raise GradingError(f"{path} is there already")
    if students is None:
        students = next((f for d in (folder, folder.parent) for n in ("Roster.csv", "names.txt")
                         if (f := d / n).is_file()), None)
    from ..settings import toml_text

    def written(target):
        try:
            return toml_text(Path(os.path.relpath(Path(target).resolve(), folder)).as_posix())
        except ValueError:  # another drive
            return toml_text(Path(target).resolve().as_posix())

    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.format(assignment=written(assignment), students="" if students else "# ",
                                    roster=written(students) if students else '"Roster.csv"', notebooks=NOTEBOOKS),
                    encoding="utf-8", newline="\n")
    return path


def _has_copy_column(path: Path) -> bool:
    if path.suffix.lower() != ".csv" or not path.is_file():
        return False
    with open(path, encoding="utf-8-sig") as f:
        return "copy" in [h.strip().strip('"').lower() for h in f.readline().split(",")]


@dataclass
class Grading:
    """A folder an assignment is graded in (:func:`read_grading`)

    :ivar folder: the folder
    :ivar assignment: the assignment file, or a problem's folder or notebook
    :ivar students_file: the class list, if there's one
    :ivar notebooks: the pattern of students' notebooks (``None``: there aren't any)
    :ivar scans: the folder of scans
    :ivar stack: whether a scan holds several students' worksheets
    :ivar timeout: seconds a cell may take
    """

    folder: Path
    assignment: Path
    students_file: Optional[Path] = None
    notebooks: Optional[str] = NOTEBOOKS
    scans: Path = Path("Scans")
    stack: bool = False
    timeout: int = 60
    _by_number: Dict[str, dict] = field(default_factory=dict, repr=False)

    def path(self, *parts: str) -> Path:
        return self.folder.joinpath(*parts)

    # ---------------------------------------------------------- what's graded

    @functools.cached_property
    def problem(self) -> ProblemFolder | None:
        """The problem graded by itself, a
        :class:`~kilojoule.assignments._problem.ProblemFolder`; ``None``
        for an assignment"""
        from ..assignments._problem import find_problem

        return None if self.assignment.suffix.lower() == ".md" else find_problem(self.assignment)

    @property
    def name(self) -> str:
        from ..assignments._dealt import assignment_name

        return self.problem.name if self.problem else assignment_name(self.assignment)

    @property
    def rubric(self) -> Path:
        """The rubric the score sheet is made from"""
        return self.problem.rubric if self.problem else self.assignment

    @functools.cached_property
    def map(self) -> Path:
        """Its worksheet's page map"""
        if not self.problem:
            return map_path(self.assignment)
        from ..assignments._layout import INSTRUCTOR_FOLDER, RUBRIC_FOLDER

        name = f"{self.problem.name}-Worksheet.json"
        inside = self.problem.folder / INSTRUCTOR_FOLDER / RUBRIC_FOLDER / name
        return inside if inside.is_file() else self.problem.folder / name

    @functools.cached_property
    def dealt(self) -> Optional[Dealt]:
        """What each copy was dealt, when they differ"""
        return None if self.problem else read_dealt(self.assignment)

    @functools.cached_property
    def choices(self) -> List[Choice]:
        """Its problems, and each version of one"""
        if self.dealt is not None:
            return self.dealt.choices
        if self.problem:
            return [Choice(1, self.problem.name, self.problem.rubric, self.problem.notebook)]
        return [c for *_, c in rubric_items(self.assignment)]

    def given(self, students: Collection[str]) -> Dealt:
        """Each student's problems, whether the copies differ or not"""
        if self.dealt is not None:
            return self.dealt
        hand = Hand("", tuple(self.choices))
        return Dealt(self.map, list(self.choices), {s: hand for s in students})

    def label(self, choice: Choice) -> str:
        """What a problem's files are named with: its name, or its number
        when the copies' differ or two problems have the same name"""
        same = {c.number for c in self.choices if c.name.casefold() == choice.name.casefold()}
        return f"P{choice.number}" if self.dealt is not None or len(same) > 1 else choice.name

    @property
    def labels(self) -> List[str]:
        return list(dict.fromkeys(self.label(c) for c in self.choices))

    def checked_as(self, choice: Choice) -> str:
        """What a problem's checks are named with"""
        from ..rubric._check import _dealt_names

        found = {(c.number, c.entry): None for c in self.choices if c.source is not None}
        names = dict(zip(found, _dealt_names(self.given(()))))
        return names[choice.number, choice.entry]

    # ---------------------------------------------------------- the students

    @functools.cached_property
    def numbered(self) -> bool:
        """Whether it's numbered copies, graded without names"""
        if self.students_file is not None and _has_copy_column(self.students_file):
            return True
        try:
            return bool(json.loads(self.map.read_text(encoding="utf-8")).get("copies"))
        except (OSError, ValueError, AttributeError):
            return False

    @property
    def covers_list(self) -> Path:
        """The copies' numbers and names: a roster's list of copies, or the
        one the names are typed into"""
        if self.students_file is not None and _has_copy_column(self.students_file):
            return self.students_file
        return self.path(SORTED, "covers.csv")

    @functools.cached_property
    def copies(self) -> Dict[str, str]:
        """``{copy: name}``, ``""`` for a name still to type in"""
        from ..rubric import read_covers

        return read_covers(self.covers_list, require_names=False) if self.numbered and self.covers_list.is_file() else {}

    def name_copy(self, copy: str, name: str) -> None:
        """Write the name on a copy's cover in ``covers.csv``

        :raises GradingError: if there's no such copy there, or another
            has the name
        """
        import csv

        path, copies, name = self.covers_list, dict(self.copies), name.strip()
        if copy not in copies:
            raise GradingError(f"Copy {copy} isn't in {path.name}")
        other = next((c for c, n in copies.items() if name and c != copy and n.casefold() == name.casefold()), None)
        if other:
            raise GradingError(f"{name} has copy {other} already")
        copies[copy] = name
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("copy", "name"), *copies.items()])
        self.copies = copies

    @functools.cached_property
    def class_list(self) -> List[str]:
        """The names in the class list, ``[]`` without one"""
        from ..assignments._assignment import read_roster

        if self.students_file is None or not self.students_file.is_file() or _has_copy_column(self.students_file):
            return []
        return read_roster(self.students_file)

    @functools.cached_property
    def students(self) -> List[str]:
        """Who's graded: copy numbers, or names from the class list, else
        from their folders of notebooks and their scans"""
        if self.numbered:
            return list(self.copies)
        if self.class_list:
            return list(self.class_list)
        found = set()
        if self.notebooks and "/{student}/" in f"/{self.notebooks}":
            above = self.path(self.notebooks.split("{student}")[0])
            if above.is_dir():
                found |= {p.name for p in above.iterdir() if p.is_dir() and not p.name.startswith(".")}
        sorted_ = self.path(SORTED)
        if sorted_.is_dir():
            found |= {p.stem for p in sorted_.glob("*.pdf") if p.stem not in ("no-copy", "covers")
                      and not any(p.stem.startswith(name) for name in found)}
        return sorted(found, key=str.casefold)

    def student_name(self, student: str) -> str:
        return self.copies.get(student, "") if self.numbered else student

    def need_students(self) -> List[str]:
        if self.students:
            return self.students
        if self.numbered:
            raise GradingError(f"There's no list of copies yet ({self.covers_list.name}): sort the scans first")
        raise GradingError("There are no students yet: give students = in grading.toml, a file with their names, or put "
                           "each one's work in Submissions/<student>/")

    # ---------------------------------------------------------- their work

    @property
    def pattern(self) -> Optional[str]:
        """The pattern of notebooks as :mod:`kilojoule.rubric` has it, where
        a numbered copy's student goes by ``{name}``"""
        if self.notebooks is None:
            return None
        text = self.notebooks.replace("{student}", "{name}") if self.numbered else self.notebooks
        return str(self.path(text))

    def work(self) -> Iterator[Tuple[str, Choice]]:
        """Each student and problem that has a notebook to look for"""
        students = self.students
        given = self.given(students)
        for student in students:
            if student in given.hands:
                for choice in given.hand(student).choices:
                    yield student, choice

    def notebooks_of(self, student: str, choice: Choice) -> List[Path]:
        """A student's notebooks for a problem; a numbered copy's by the
        student's name, else by the copy number typed in it"""
        from ..rubric._packets import _matches

        if self.pattern is None or choice.source is None:
            return []
        name, problem = self.student_name(student), self.checked_as(choice)
        found = _matches(self.pattern, student=student, name=name, problem=problem) if name else []
        if not found and self.numbered:
            found = self._typed(problem).get(student, [])
            found = found if len(found) == 1 else []
        return [p for p in found if p.suffix.lower() == ".ipynb" and not p.name.startswith(".kj-copy-")]

    def _typed(self, problem: str) -> Dict[str, List[Path]]:
        """A problem's notebooks by the copy number typed in them"""
        from ..rubric._anonymous import notebook_copy
        from ..rubric._packets import _fill, _working_file

        if problem not in self._by_number:
            found: Dict[str, List[Path]] = {}
            pattern = _fill(self.pattern, problem=glob.escape(problem), name="*", student="*")
            for path in sorted(Path(p) for p in glob.glob(pattern)):
                try:
                    copy = notebook_copy(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError, AttributeError):
                    continue
                if copy and not _working_file(path):
                    found.setdefault(copy, []).append(path)
            self._by_number[problem] = found
        return self._by_number[problem]

    def any_notebooks(self) -> bool:
        return any(self.notebooks_of(s, c) for s, c in self.work())

    def scan_files(self) -> List[Path]:
        return sorted(p for p in self.scans.glob("*.pdf")) if self.scans.is_dir() else []

    def scans_of(self, student: str) -> List[Path]:
        """A student's sorted scan"""
        exact = self.path(SORTED, f"{student}.pdf")
        if exact.is_file() or self.numbered:
            return [exact] if exact.is_file() else []
        return sorted(p for p in self.path(SORTED).glob("*.pdf") if re.match(re.escape(student) + r"\W", p.name, re.I)
                      ) if self.path(SORTED).is_dir() else []

    def own_pdf(self, student: str, choice: Choice, notebooks: List[Path]) -> Optional[Path]:
        """The PDF a student made of their notebook, which has their hand
        work in it"""
        from ..rubric._packets import _matches

        if self.numbered or self.pattern is None:  # it names them
            return None
        beside = [p.with_suffix(".pdf") for p in notebooks if p.with_suffix(".pdf").is_file()]
        if beside:
            return beside[0]
        found = [p for p in _matches(self.pattern.removesuffix(".ipynb") + ".pdf", student=student, name=student,
                                     problem=choice.name) if "-worksheet" not in p.name.lower()]
        return found[0] if len(found) == 1 else None

    # ---------------------------------------------------------- the record

    @functools.cached_property
    def record(self) -> dict:
        try:
            data = json.loads(self.path(RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def digest(self, *files: Path) -> Dict[str, str]:
        """Files and their SHA-256, by their paths from here"""
        found = {}
        for path in files:
            digest = sha256(path)
            if digest:
                try:
                    found[Path(os.path.relpath(path, self.folder)).as_posix()] = digest
                except ValueError:  # another drive
                    found[Path(path).as_posix()] = digest
        return found

    def note(self, step: str, inputs: Dict[str, str], done: Done, **more: Any) -> Done:
        """Record what a step was made from"""
        self.record[step] = {"when": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "inputs": inputs,
                             "warnings": done.warnings, **more}
        self.path(RECORD).write_text(json.dumps(self.record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                     newline="\n")
        return done

    # what each step is made from, for its record and for status()

    def inputs(self, step: str) -> Dict[str, str]:
        folder = lambda name, pattern: sorted(self.path(name).glob(pattern)) if self.path(name).is_dir() else []  # noqa: E731
        if step == "sort":
            return self.digest(*self.scan_files(), self.map)
        if step == "score":
            answers = [c.answers for c in self.choices if c.answers is not None]
            return self.digest(*folder(CHECKS, "*.json"), *answers)
        if step == "packets":
            return self.digest(*folder(COMBINED, "*.pdf"), *folder(CHECKS, "*-Checks.pdf"))
        if step == "fill":
            return self.digest(self.path(SCORES), self.path(CODES), *{c.rubric for c in self.choices})
        if step == "return":
            return self.digest(*(p for p in self.marked().values() if p), *folder(RUBRICS, "*.pdf"))
        if step == "link":
            return self.digest(self.covers_list, self.path(TOTALS), *folder(RETURN, "*.pdf"))
        raise KeyError(step)

    @property
    def marked_folder(self) -> Optional[Path]:
        """``Packets_Marked``, once there's a packet in it; else they're
        marked where they are"""
        folder = self.path(MARKED)
        return folder if folder.is_dir() and any(folder.glob("*.pdf")) else None

    def marked(self) -> Dict[str, Optional[Path]]:
        """Each packet, and the copy of it with the marks: itself, when
        they're marked where they are, or ``None`` for one not in
        ``Packets_Marked`` yet

        :raises GradingError: if there are two copies of one there
        """
        from ..rubric._packets import _marked_copy

        found: Dict[str, Optional[Path]] = {}
        for path in sorted(self.path(PACKETS).glob("*-Grading.pdf")) if self.path(PACKETS).is_dir() else ():
            try:
                found[path.name] = Path(_marked_copy(path, self.marked_folder)) if self.marked_folder else path
            except FileNotFoundError:
                found[path.name] = None
            except FileExistsError as error:
                raise GradingError(str(error)) from None
        return found

    def marked_names(self) -> List[str]:
        """The packets marked so far: in ``Packets_Marked``, or in place"""
        built = self.record.get("packets", {}).get("outputs", {})
        return [name for name, copy in self.marked().items() if copy is not None and (
            copy.parent != self.path(PACKETS) or (name in built and sha256(copy) != built[name]))]
