"""What each copy of an assignment gets (roadmap feature 22, step 4, D131, D134)

An assignment file lists its problems by path, or by ID from a problem
bank, and can draw some of them; ``versions:`` deals versions of them to
the numbered copies::

    problems:
      - HT-0142                       # Cylinder in crossflow
      - draw: 1
        from: [HT-0150, HT-0151, HT-0157]
      - draw: 1
        where: {geometry: tube bank, kind: exam}
      - problem: P4/P4.ipynb
        version: C
    versions: 4
    copies: 40

- **A copy has one version letter.** ``versions: 4`` deals ``A``, ``B``,
  ``C``, ``D``, ``A`` ... in printing order, so the copies next to each
  other differ. Each of its problems is that version, or version A if
  nothing in it varies. ``versions: [B, C, D]`` names the letters.
  ``version: C`` on a problem gives it to every copy.
- **Every copy can be different.** ``versions: unique`` gives each copy a
  letter of its own, passing over letters that would repeat an earlier
  copy's values, so no two exams are the same (:func:`_unique_letters`).
- **A problem has one number.** ``draw: 2`` takes two of the exam's
  numbers and splits the problems it draws from between them, in turn, so
  a problem is Problem 1 on every copy that has it: one rubric, one
  column of scores. Each is dealt about as often as the others, and never
  to two copies in a row when there's a choice. The deal comes from a seed
  (the assignment's name and the course's salt), so a rebuild deals the
  same.
- **Where the files go.** A problem listed by path is built in its own
  folder, as ever, and its version B in ``Versions/B``. One listed by ID
  stays as it is in its bank (only its versions' notebooks are made
  there): the student version, rubric and answers made for this assignment
  go in ``<name>-Problems/HT-0142/`` beside the assignment file.

The page map records what each copy was dealt, and :func:`read_dealt`
reads it back for sorting and grading.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from ..rubric._render import ENTRY_OPTIONS, problem_entries
from ._layout import (INSTRUCTOR_FOLDER, RUBRIC_FOLDER, STUDENT_FOLDER, answers_path, in_layout, rubric_path,
                      student_path)
from ._problem import ProblemFolder

if TYPE_CHECKING:
    from ..problems._vary import Plan

#: ``versions:`` for a different exam on each copy
UNIQUE = "unique"
#: how many letters are looked at for each copy of a unique exam
LOOK_AHEAD = 200
#: the folder, after the assignment's name, of what's made for problems listed by ID
PROBLEMS_SUFFIX = "-Problems"


@dataclass(frozen=True)
class Choice:
    """A problem in one version, as some copies get it

    :ivar number: its number in the assignment
    :ivar entry: its ID or path, as the assignment file writes it
    :ivar rubric: its rubric (the hand-written one, for a problem without
        a notebook)
    :ivar source: its source notebook, version A (``None`` without one)
    :ivar version: its letter
    :ivar varied: whether it has varied givens, so its letter means
        something
    :ivar id: its ID, listed by one
    :ivar outputs: the folder its student version, rubric and answers go
        in, for one listed by ID (``None``: its own)
    :ivar title: its bank's title for it, listed by ID: a notebook's
        first heading may have its course's numbering ("Example 1.1c: ...")
    """

    number: int
    entry: str
    rubric: Path
    source: Optional[Path] = None
    version: str = "A"
    varied: bool = False
    id: str = ""
    outputs: Optional[Path] = None
    title: str = ""

    @property
    def notebook(self) -> Optional[Path]:
        """This version's notebook"""
        from ..problems._vary import VERSIONS_FOLDER

        if self.source is None or self.version == "A":
            return self.source
        return self.source.parent / VERSIONS_FOLDER / self.version / self.source.name

    @property
    def name(self) -> str:
        """The problem's name: its notebook's (or its rubric's)"""
        if self.source is None:
            return self.rubric.stem.removesuffix("-Rubric")
        return self.source.stem

    @property
    def label(self) -> str:
        """How reports and the page map name it: ``HT-0142 B``"""
        return (self.id or self.name) + (f" {self.version}" if self.varied else "")

    @property
    def student(self) -> Optional[Path]:
        """Where its student version goes"""
        if self.source is None:
            return None
        if self.outputs is not None:
            return self.outputs / STUDENT_FOLDER / self.source.name
        notebook = self.notebook
        return student_path(notebook) if in_layout(notebook) else notebook.parent / "student" / notebook.name

    @property
    def answers(self) -> Optional[Path]:
        """Where its answers file goes"""
        if self.source is None:
            return None
        if self.outputs is not None:
            return self.outputs / INSTRUCTOR_FOLDER / f"{self.source.stem}-Answers.toml"
        notebook = self.notebook
        return answers_path(notebook) if in_layout(notebook) else notebook.with_name(
            f"{notebook.stem}-Answers.toml")


@dataclass
class AssignedProblem(ProblemFolder):
    """A problem folder as an assignment uses it: its student version,
    rubric and answers are the ones made for the assignment"""

    choice: Optional[Choice] = None

    @property
    def student(self) -> Path:
        return self.choice.student

    @property
    def rubric(self) -> Path:
        return self.choice.rubric

    @property
    def answers(self) -> Path:
        return self.choice.answers


def assigned_problem(choice: Choice) -> Optional[AssignedProblem]:
    """The problem folder of a choice, or ``None`` without a notebook"""
    if choice.source is None:
        return None
    return AssignedProblem(choice.notebook.parent, choice.notebook, choice.name, choice)


@dataclass
class Slot:
    """One of an assignment's problem numbers, and the problems it may be

    :ivar number: the number
    :ivar options: a :class:`Choice` (in version A) for each problem
    :ivar version: the version every copy gets (``version: C``), or
        ``None`` for the copy's
    """

    number: int
    options: List[Choice]
    version: Optional[str] = None

    def choice(self, option: int, letter: str) -> Choice:
        """Its problem `option` for a copy of version `letter`"""
        base = self.options[option]
        letter = (self.version or letter) if base.varied else "A"
        return base if letter == "A" else _version_of(base, letter)


def _version_of(base: Choice, letter: str) -> Choice:
    from dataclasses import replace

    from ..problems._vary import VERSIONS_FOLDER

    outputs = base.outputs / VERSIONS_FOLDER / letter if base.outputs is not None else None
    choice = replace(base, version=letter, outputs=outputs)
    return replace(choice, rubric=_rubric(choice.notebook, outputs))


def _rubric(notebook: Path, outputs: Optional[Path]) -> Path:
    if outputs is None:
        return rubric_path(notebook)
    return outputs / INSTRUCTOR_FOLDER / RUBRIC_FOLDER / f"{notebook.stem}-Rubric.md"


@dataclass(frozen=True)
class Hand:
    """What one copy gets

    :ivar version: its letter, or ``""`` when every copy has the same
    :ivar choices: its problems, in order
    """

    version: str
    choices: Tuple[Choice, ...]

    def choice(self, problem: str) -> Optional[Choice]:
        """Its problem named `problem`: ``P1`` (or 1), an ID, or the
        problem's name; ``None`` if this copy doesn't have it"""
        text = str(problem).strip()
        for c in self.choices:
            if text in (f"P{c.number}", str(c.number), c.id or None, c.name, c.label):
                return c
        return None

    def names(self, choice: Choice) -> List[str]:
        """The names its files may go by: the problem's, its ID and
        ``P1``, less any that would name another of its problems"""
        return [n for n in (choice.name, choice.id, f"P{choice.number}") if n and self.choice(n) == choice]


@dataclass
class Deal:
    """What an assignment's copies get

    :ivar slots: a :class:`Slot` for each problem number
    :ivar letters: the versions dealt in turn
    :ivar hands: a :class:`Hand` for each copy, in printing order (one,
        for an assignment without copies)
    :ivar unique: whether each copy's exam is different (``versions:
        unique``)
    :ivar varied: for a unique one, what the versions are drawn from, as
        text
    """

    slots: List[Slot]
    letters: List[str]
    hands: List[Hand]
    unique: bool = False
    varied: List[str] = field(default_factory=list)

    @property
    def choices(self) -> List[Choice]:
        """Every problem and version dealt, by number, in the order the
        assignment file lists them"""
        order = {}
        for slot in self.slots:
            for k, option in enumerate(slot.options):
                order[slot.number, option.entry] = k
        found = {c: None for hand in self.hands for c in hand.choices}
        return sorted(found, key=lambda c: (c.number, order[c.number, c.entry], len(c.version), c.version))

    @property
    def dealt(self) -> bool:
        """Whether copies can differ: versions, or more than one problem
        for a number"""
        return self.unique or len(self.letters) > 1 or any(len(s.options) > 1 for s in self.slots)

    def name(self, choice: Choice) -> str:
        """What a report calls a choice: ``P1``, or ``P1, HT-0142 B``"""
        slot = next(s for s in self.slots if s.number == choice.number)
        if len(slot.options) > 1 or choice.varied and (self.dealt or choice.version != "A"):
            return f"P{choice.number}, {choice.label}"
        return f"P{choice.number}"

    def rules(self) -> str:
        """The deal's rules, as text: part of what the worksheet's key is
        hashed from, so numbers are kept only for the same deal"""
        return json.dumps([[s.number, s.version, [c.id or c.entry for c in s.options]] for s in self.slots]
                          + [[UNIQUE, *self.varied] if self.unique else self.letters])


# ------------------------------------------------------------ the file


def assignment_name(manifest: str | Path) -> str:
    """The assignment's name: its file's, less a ``-Rubric``"""
    return Path(manifest).stem.removesuffix("-Rubric")


def map_path(manifest: str | Path) -> Path:
    """The page map of an assignment file, ``<name>-Worksheet.json``"""
    manifest = Path(manifest)
    return manifest.with_name(f"{assignment_name(manifest)}-Worksheet.json")


def parse_versions(value: str | list[str] | None, where: str = "versions") -> object:
    """``versions:`` as a list of letters, or :data:`UNIQUE`

    :param value: a count, ``unique`` (``per-copy`` means the same), or a
        list of letters
    :raises ValueError: for anything else
    """
    from ..problems._vary import letters

    if value in (None, "", []):
        return ["A"]
    if isinstance(value, (list, tuple)):
        found = [str(v).strip().upper() for v in value]
        if not all(v.isascii() and v.isalpha() for v in found):
            raise ValueError(f"{where}: {', '.join(map(str, value))}: versions are named by letters, A, B, C ...")
        if len(set(found)) != len(found):
            raise ValueError(f"{where}: a version is listed twice: {', '.join(found)}")
        return found
    text = str(value).split(" #")[0].strip()
    if text.lower().replace(" ", "-") in (UNIQUE, "per-copy"):
        return UNIQUE
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"{where}: {text!r} should be how many versions to deal, a list of letters "
                         f"([B, C, D]), or {UNIQUE} for a different exam on every copy")
    return letters(int(text), start=0)


class _Banks:
    """The problem banks an assignment file's folder finds, loaded once"""

    def __init__(self, folder: Path):
        self.folder = folder
        self._library = None

    @property
    def library(self):
        if self._library is None:
            from ..problems import Library

            self._library = Library()
            self._library.reload(self.folder)
        return self._library

    def get(self, pid: str, manifest: Path):
        try:
            problem = self.library.get(pid)
        except KeyError as e:
            raise ValueError(f"{manifest.name} lists {pid}: {e.args[0] if e.args else e}") from None
        if problem.notebook is None:
            raise ValueError(f"{manifest.name} lists {pid}, whose folder has no source notebook ({problem.folder})")
        return problem

    def where(self, conditions: dict, manifest: Path) -> list:
        from ..problems import ProblemList

        found = ProblemList(sorted(self.library.problems().values(), key=lambda p: p.id))
        try:
            return [p.id for p in found.where(**conditions) if p.notebook is not None]
        except ValueError as e:
            raise ValueError(f"{manifest.name}: where: {e}") from None


def _option(number: int, entry: str, manifest: Path, banks: _Banks) -> Choice:
    """The problem an entry names, in version A"""
    from ..problems._bank import ID_RE
    from ..problems._vary import VaryError, has_varied_givens

    folder = manifest.parent
    path = (folder / entry).resolve()
    if path.is_dir():  # a problem folder: its source notebook
        from ._problem import find_problem

        try:
            path = find_problem(path).notebook
        except ValueError as e:
            raise ValueError(f"{manifest.name} lists {entry}: {e}") from None
        entry = Path(os.path.relpath(path, folder)).as_posix()
    if path.suffix.lower() == ".ipynb":
        if not path.exists():
            raise FileNotFoundError(f"{manifest.name} lists {entry}, which doesn't exist ({path})")
        source, pid, outputs, title = path, "", None, ""
    elif ID_RE.match(entry.strip().upper()) and not path.exists():
        problem = banks.get(entry.strip().upper(), manifest)
        source, pid, title = Path(problem.notebook).resolve(), problem.id, problem.title
        outputs = folder / f"{assignment_name(manifest)}{PROBLEMS_SUFFIX}" / pid
    elif not path.exists():
        raise FileNotFoundError(f"{manifest.name} lists {entry}, which doesn't exist ({path})")
    else:
        return Choice(number, entry, path)  # a hand-written rubric
    try:
        varied = has_varied_givens(source)
    except VaryError as e:
        raise ValueError(f"{manifest.name} lists {entry}: its varied givens: {e}") from None
    return Choice(number, entry, _rubric(source, outputs), source, "A", varied, pid, outputs, title)


def read_slots(manifest: str | Path, front: str | None = None) -> List[Slot]:
    """An assignment file's problem numbers, and the problems each may be

    :raises ValueError: for an entry that can't be read, an ID no bank
        has, a pool too small to draw from, or a problem listed twice
    """
    manifest = Path(manifest).resolve()
    banks = _Banks(manifest.parent)
    slots: List[Slot] = []
    for item in problem_entries(manifest, front):
        slots += _entry_slots(item, len(slots) + 1, manifest, banks)
    seen: Dict[Path, int] = {}
    for slot in slots:
        for option in slot.options:
            key = option.source or option.rubric
            if key in seen:
                where = f"problems {seen[key]} and {slot.number}" if seen[key] != slot.number \
                    else f"problem {slot.number}, twice"
                raise ValueError(f"{manifest.name}: {option.entry} is listed for {where}: a problem has one number")
            seen[key] = slot.number
        names = [option.id or option.name for option in slot.options]
        same = sorted({n for n in names if names.count(n) > 1})
        if same:
            raise ValueError(f"{manifest.name}: problem {slot.number} draws from problems with the same name "
                             f"({', '.join(same)}): rename one, so reports and files can tell them apart")
    return slots


def _entry_slots(item, first: int, manifest: Path, banks: _Banks) -> List[Slot]:
    """The slots of one entry of ``problems:``, numbered from `first`"""
    if isinstance(item, str):
        item = {"problem": item}
    unknown = [k for k in item if k not in ENTRY_OPTIONS]
    if unknown:
        raise ValueError(f"{manifest.name}: problems: doesn't know {', '.join(unknown)}: "
                         f"(it takes {', '.join(ENTRY_OPTIONS)})")
    version = item.get("version")
    if version is not None:
        version = parse_versions([version], f"{manifest.name}: version")[0]
    if "draw" in item:
        return _drawn(item, version, first, manifest, banks)
    if not item.get("problem") or "from" in item or "where" in item:
        raise ValueError(f"{manifest.name}: an entry of problems: is a problem, or draw: with from: or where:")
    slot = Slot(first, [_option(first, str(item["problem"]), manifest, banks)], version)
    if version not in (None, "A") and not slot.options[0].varied:
        raise ValueError(f"{manifest.name}: version {version} of {item['problem']}: it has no varied givens")
    return [slot]


def _drawn(item: dict, version, first: int, manifest: Path, banks: _Banks) -> List[Slot]:
    """The slots of a ``draw:`` entry: the problems it draws from, split
    between its numbers in turn"""
    if ("from" in item) == ("where" in item) or "problem" in item:
        raise ValueError(f"{manifest.name}: draw: takes from: (a list of problems) or where: (a search), one of them")
    try:
        count = int(str(item["draw"]))
    except ValueError:
        count = 0
    if count < 1:
        raise ValueError(f"{manifest.name}: draw: {item['draw']} should be how many problems to draw")
    if "from" in item:
        pool = item["from"] if isinstance(item["from"], list) else [item["from"]]
        what = "from:"
    else:
        if not isinstance(item["where"], dict) or not item["where"]:
            raise ValueError(f"{manifest.name}: where: takes facets, as {{geometry: tube bank, kind: exam}}")
        pool = banks.where(item["where"], manifest)
        what = "where: " + ", ".join(f"{k}: {v}" for k, v in item["where"].items())
    pool = [str(p) for p in pool if p]
    if len(pool) < count:
        raise ValueError(f"{manifest.name}: draw: {count}, but {what} gives {len(pool)}"
                         + (f" ({', '.join(pool)})" if pool else ""))
    return [Slot(first + k, [_option(first + k, entry, manifest, banks) for entry in pool[k::count]], version)
            for k in range(count)]


def plan_deal(manifest: str | Path, count: int = 0, versions: str | list[str] | None = None,
              front: str | None = None) -> Deal:
    """What each of `count` copies gets

    :param versions: instead of the file's ``versions:``
    :raises ValueError: when ``versions: unique`` can't give every copy a
        different exam
    """
    from ..problems._vary import find_salt, seed
    from ..rubric._frontmatter import front_matter_value, split_front_matter

    manifest = Path(manifest).resolve()
    if front is None:
        front = split_front_matter(manifest.read_text(encoding="utf-8"))[0]
    slots = read_slots(manifest, front)
    turn = parse_versions(front_matter_value(front, "versions") if versions is None else versions)
    unique, drawn = turn == UNIQUE, None
    salt = find_salt(manifest.parent)[0]
    columns = []
    for slot in slots:
        rng = random.Random(seed(assignment_name(manifest), f"draw {slot.number}", 0, salt))
        columns.append(_deal_options(len(slot.options), max(count, 1), rng))
    if unique:
        drawn = DrawnValues()
        turn = _unique_letters(slots, columns, max(count, 1), manifest, drawn)
    elif not any(option.varied and slot.version is None for slot in slots for option in slot.options):
        turn = turn[:1]  # nothing to deal versions of
    several = unique or len(turn) > 1
    hands = [Hand(turn[k % len(turn)] if several else "",
                  tuple(slot.choice(column[k], turn[k % len(turn)]) for slot, column in zip(slots, columns)))
             for k in range(max(count, 1))]
    return Deal(slots, turn, hands, unique, drawn.describe(slots) if unique else [])


class DrawnValues:
    """The values of problems' versions, to tell which are the same: a
    version's own if it's built, else its first draw's (which its checks
    may still reject, so a deal is planned again once they're built)"""

    def __init__(self) -> None:
        self._plans: Dict[Path, object] = {}
        self._values: Dict[Tuple[Path, str], tuple] = {}

    def plan(self, source: Path) -> Plan:
        from ..problems._vary import read_plan

        if source not in self._plans:
            self._plans[source] = read_plan(source)
        return self._plans[source]

    def __call__(self, choice: Choice) -> tuple:
        """A choice's problem and values, which another with the same
        ones equals"""
        key = (choice.source or choice.rubric, choice.version if choice.varied else "A")
        if key not in self._values:
            self._values[key] = (str(key[0]), *(self._drawn(choice) if choice.varied else ()))
        return self._values[key]

    def _drawn(self, choice: Choice) -> tuple:
        from ..problems._vary import TRIES, VERSIONS_FOLDER, read_record, version_state
        from ._problem import find_problem

        plan, a = self.plan(choice.source), {}
        for name, value in plan.version_a().items():
            a[name] = value.value
        found = a
        if choice.version != "A":
            if version_state(find_problem(choice.source), choice.version) == "built":
                found = read_record(choice.source.parent / VERSIONS_FOLDER / choice.version).get("values") or {}
            else:
                for attempt in range(TRIES):
                    found = {n: v.value for n, v in plan.draw(choice.version, attempt).items()}
                    if any(found[n] != a[n] for n in found):
                        break
        return tuple(sorted((n, float(v) if isinstance(v, (int, float)) else v) for n, v in found.items()))

    def describe(self, slots: List[Slot]) -> List[str]:
        """What the versions of the slots' problems are drawn from"""
        return [line for slot in slots for option in slot.options if option.varied
                for line in self.plan(option.source).describe()]


def _unique_letters(slots: List[Slot], columns: List[List[int]], count: int, manifest: Path,
                    values: DrawnValues) -> List[str]:
    """A letter for each copy, so that no two copies' exams are the same

    Version A, the notebook as written, isn't dealt: it may be in a bank
    others have seen. Each copy gets the first letter, of the next
    :data:`LOOK_AHEAD`, whose problems all have values no earlier copy
    has, or the one with the fewest that do. More copies continue the
    same letters.

    :raises ValueError: when a copy's exam would be an earlier one's
    """
    from ..problems._vary import letters

    used, exams, dealt, start = set(), {}, [], 1
    for k in range(count):
        best = None
        for n, letter in enumerate(letters(LOOK_AHEAD, start), start):
            hand = [(slot, slot.choice(column[k], letter)) for slot, column in zip(slots, columns)]
            exam = tuple(values(choice) for _, choice in hand)
            if exam not in exams:
                # a problem given in one version, or with nothing varied, is meant to be shared
                shared = sum(v in used for v, (slot, c) in zip(exam, hand) if c.varied and slot.version is None)
                if best is None or shared < best[0]:
                    best = (shared, n, letter, exam)
                if not shared:
                    break
            if not any(c.varied and slot.version is None for slot, c in hand):
                break  # every letter gives the same exam
        if best is None:
            raise ValueError(f"{manifest.name}: versions: {UNIQUE}: only {k} different exam{'s' * (k != 1)} can be "
                             f"dealt, not {count}: vary more givens (#[vary=...]), or give them wider ranges or "
                             "smaller steps")
        _, n, letter, exam = best
        used.update(exam)
        exams[exam] = k
        dealt.append(letter)
        start = n + 1
    return dealt


def _deal_options(options: int, count: int, rng: random.Random) -> List[int]:
    """One of `options` for each of `count` copies: each about as often as
    the others, and never the same twice in a row when there's a choice.
    More copies continue the same sequence."""
    if options == 1:
        return [0] * count
    given, sequence = [0] * options, []
    for _ in range(count):
        others = [k for k in range(options) if not sequence or k != sequence[-1]]
        least = min(given[k] for k in others)
        pick = rng.choice([k for k in others if given[k] == least])
        given[pick] += 1
        sequence.append(pick)
    return sequence


# ------------------------------------------------------- the page map


def relative(path: Optional[Path], folder: Path) -> Optional[str]:
    """`path` from `folder`, as the page map writes it (as it is, on
    another drive)"""
    if path is None:
        return None
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def choice_record(choice: Choice, folder: Path) -> dict:
    """A choice as the page map lists it (its title, points and values are
    added by the build)"""
    return {"label": choice.label, "entry": choice.entry, "id": choice.id or None,
            "version": choice.version if choice.varied else None,
            "notebook": relative(choice.notebook, folder), "source": relative(choice.source, folder),
            "rubric": relative(choice.rubric, folder), "outputs": relative(choice.outputs, folder)}


def _read_choice(number: int, data: dict, folder: Path) -> Choice:
    def path(name):
        return (folder / data[name]).resolve() if data.get(name) else None

    return Choice(number, data.get("entry") or "", path("rubric"), path("source"), data.get("version") or "A",
                  bool(data.get("version")), data.get("id") or "", path("outputs"))


@dataclass
class Dealt:
    """What a built assignment's copies were dealt, read from its page map

    :ivar map: the page map
    :ivar choices: every problem and version dealt, by number
    :ivar hands: copy number -> its :class:`Hand`
    :ivar unique: whether every copy's exam is different
    :ivar handouts: the folder of the copies' folders to hand out, or
        ``None`` (none, or named for the students, beside their roster)
    """

    map: Path
    choices: List[Choice] = field(default_factory=list)
    hands: Dict[str, Hand] = field(default_factory=dict)
    unique: bool = False
    handouts: Optional[Path] = None

    @property
    def options(self) -> Dict[int, List[Choice]]:
        """number -> its problems, each in the first version dealt"""
        found: Dict[int, Dict[str, Choice]] = {}
        for choice in self.choices:
            found.setdefault(choice.number, {}).setdefault(choice.entry, choice)
        return {n: list(c.values()) for n, c in sorted(found.items())}

    def hand(self, copy: str) -> Hand:
        """What copy `copy` was dealt

        :raises KeyError: for a number the map doesn't have
        """
        try:
            return self.hands[str(copy)]
        except KeyError:
            raise KeyError(f"copy {copy} isn't in {self.map.name}") from None

    def row(self, choice: Choice) -> str | int:
        """The problem number of a choice's rows in the score sheet: 1, or
        ``"1-2"`` for the second problem number 1 is drawn from"""
        found = [c.entry for c in self.options[choice.number]]
        return choice.number if len(found) == 1 else f"{choice.number}-{found.index(choice.entry) + 1}"

    def text(self, choice: Choice) -> str:
        """What tells a choice from the others for its number: ``version
        B``, ``HT-0142 version B``, or ``""``"""
        drawn = [choice.id or choice.name] if len(self.options[choice.number]) > 1 else []
        return " ".join(drawn + ([f"version {choice.version}"] if choice.varied else []))


def read_dealt(path: str | Path) -> Optional[Dealt]:
    """What an assignment's copies were dealt: from its page map
    (``<name>-Worksheet.json``) or its assignment file, whose map is
    beside it; ``None`` if there's no map, or every copy is the same"""
    path = Path(path).resolve()
    if path.suffix.lower() != ".json":
        path = map_path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("dealt"):
        return None
    result = Dealt(path, unique=bool(data.get("unique")),
                   handouts=path.parent / data["handouts"] if data.get("handouts") else None)
    labels = {}
    for problem in data.get("problems") or []:
        for record in problem.get("choices") or []:
            choice = _read_choice(problem["number"], record, path.parent)
            result.choices.append(choice)
            labels[problem["number"], record["label"]] = choice
    for number, hand in data["dealt"].items():
        result.hands[number] = Hand(hand.get("version") or "", tuple(
            labels[n, label] for n, label in enumerate(hand["problems"], start=1)))
    return result


def as_dealt(value: str | Path | Dealt | None) -> Optional[Dealt]:
    """`value` as a :class:`Dealt`: one already, a page map or an
    assignment file

    :raises ValueError: if its copies are all the same, or it has no map
    """
    if value is None or isinstance(value, Dealt):
        return value
    found = read_dealt(value)
    if found is None:
        raise ValueError(f"{Path(value).name} has no copies with different versions or problems: build it with "
                         "versions: or draw:, and copies:, first")
    return found


def rubric_items(manifest: str | Path, copy: str | None = None,
                 deal: Optional[Deal] = None) -> List[Tuple[int, int, int, Choice]]:
    """The rubrics an assignment's combined rubric has, as ``(number, k,
    of, choice)``: the choice is the `k`-th of the `of` problems its
    number may be

    :param copy: a copy's number: the problems and versions it was dealt
    :param deal: the deal, while building (default: the page map's, else
        planned from the file)
    :raises KeyError: for a copy the page map doesn't have
    """
    from ..rubric._frontmatter import front_matter_value, split_front_matter

    manifest = Path(manifest).resolve()
    if deal is None:
        dealt = read_dealt(manifest)
        if copy is not None and dealt is not None:
            return [(c.number, 1, 1, c) for c in dealt.hand(copy).choices]
        if dealt is not None:
            options = dealt.options
        else:
            front = split_front_matter(manifest.read_text(encoding="utf-8"))[0]
            text = str(front_matter_value(front, "copies") or "0").split(" #")[0].strip()
            deal = plan_deal(manifest, int(text) if text.isdigit() else 0, front=front)
    if deal is not None:
        options = Dealt(map_path(manifest), deal.choices).options
    return [(n, k, len(found), c) for n, found in options.items() for k, c in enumerate(found, start=1)]
