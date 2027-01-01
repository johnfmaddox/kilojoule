"""How each grading step stands (:func:`status`), without doing any"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from ._folder import (CHECKS, CODES, COMBINED, KEY, MARKED, NAMED_RETURN, NAMED_TOTALS, PACKETS, RETURN, RUBRICS, SCORES,
                      SORTED, TOTALS, Grading, read_grading)
from ._steps import _count, _here, combine_from, combined_name

#: the groups steps are shown in
GROUPS = {"ready": "Get it ready", "mark": "Mark", "back": "Give it back"}
#: how a step can stand, and how the command line marks it
STATES = {"done": "x", "look": "!", "stale": "~", "todo": " ", "problem": "?"}


@dataclass
class Step:
    """How a step stands

    :ivar id: its name: the command's, for one that has one
    :ivar label: what it does
    :ivar group: which of :data:`GROUPS` it's in
    :ivar state: ``done``; ``look``, done with something to check;
        ``stale``, done before what it was made from changed; ``todo``;
        or ``problem``, it can't be done as things are
    :ivar note: a few words on it
    :ivar run: whether there's a command for it
    :ivar covers: what it makes, which may not be there yet
    :ivar open: the files to work in, for one done by hand
    :ivar lines: what to check
    :ivar help: what it does, at more length
    :ivar when: when its command last did it, as an ISO time
    """

    id: str
    label: str
    group: str
    state: str = "todo"
    note: str = ""
    run: bool = True
    covers: List[Path] = field(default_factory=list)
    open: List[Path] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)
    help: str = ""
    when: str = ""


def in_repository(folder: Path) -> Optional[Path]:
    """The repository a folder is in, or ``None``"""
    return next((d for d in (folder, *folder.parents) if (d / ".git").exists()), None)


def status(folder: str | Path | Grading = ".") -> List[Step]:
    """How each step of grading stands, in order::

        from kilojoule.grading import status
        for step in status("HW 3"):
            print(step.label, "|", step.state, "|", step.note)
        # Sort the scans | done | 2 scans
        # Check the notebooks | todo | no notebooks yet
        # Make the score sheet | todo | 2 students
        # ... and so on, to the PDFs to return

    :param folder: the grading folder
    :returns: the steps, each with how it stands and what it's waiting for
    :raises GradingError: if the folder has no ``grading.toml``, or it
        can't be followed
    """
    grading = read_grading(folder.folder if isinstance(folder, Grading) else folder)
    steps = [_sort, _names, _check, _sheet, _score, _combine, _packets, _mark, _enter, _fill, _return, _link]
    found = []
    for step in steps:
        try:
            made = step(grading)
        except (ValueError, OSError, KeyError) as error:
            made = Step(*_LABELS[step.__name__.strip("_")], state="problem", run=step not in (_names, _mark, _enter),
                        note="look at what's wrong",
                        lines=[_here(grading, str(error.args[0] if isinstance(error, KeyError) else error))])
        if made is not None:
            made.when = grading.record.get(made.id, {}).get("when", "")
            found.append(made)
    return found


_LABELS = {name: (name, label, group) for name, label, group in [
    ("sort", "Sort the scans", "ready"),
    ("names", "Type in the names", "ready"),
    ("check", "Check the notebooks", "ready"),
    ("sheet", "Make the score sheet", "ready"),
    ("score", "Score correct answers", "ready"),
    ("combine", "Combine each student's work", "ready"),
    ("packets", "Build the packets", "ready"),
    ("mark", "Mark the packets", "mark"),
    ("enter", "Enter the scores", "mark"),
    ("fill", "Fill in the rubrics", "back"),
    ("return", "Make the PDFs to return", "back"),
    ("link", "Put the names back", "back"),
]}


def _step(name: str, **given) -> Step:
    return Step(*_LABELS[name], **given)


def _made(grading: Grading, step: Step, there: bool) -> Step:
    """Say how a step stands by its record"""
    record = grading.record.get(step.id)
    if not there or record is None:
        if there:
            step.state, step.note = "done", step.note or "not made by this command"
        return step
    if "inputs" in record and step.id in ("sort", "score", "packets", "fill", "return", "link") \
            and record["inputs"] != grading.inputs(step.id):
        step.state, step.note = "stale", "what it's made from has changed"
        return step
    step.lines = list(record.get("warnings", []))
    step.state = "look" if step.lines else "done"
    return step


def _sort(grading: Grading) -> Optional[Step]:
    step = _step("sort", covers=[grading.path(SORTED)], help="Read the code on each page of the scanned worksheets, and "
                 "write each student's pages, in order, to a PDF of their own.")
    scans, there = grading.scan_files(), grading.path(SORTED).is_dir()
    if not scans and not there:
        if grading.any_notebooks():
            return None  # it's all in the notebooks
        step.note, step.open = "no scans yet", [grading.scans]
        return step
    step.note = _count(len(scans), "scan")
    return _made(grading, step, there)


def _names(grading: Grading) -> Optional[Step]:
    if not grading.numbered or not grading.covers_list.is_file():
        return None
    covers = grading.path(SORTED, "covers.pdf")
    step = _step("names", run=False, open=[*([covers] if covers.is_file() else []), grading.covers_list],
                 help=f"Type the name on each cover in covers.pdf beside its number in {grading.covers_list.name}. "
                      "Notebooks are found by the names, and scores go back by them; the packets have only the numbers.")
    copies = grading.copies  # says what's wrong in it
    left = [c for c, name in copies.items() if not name]
    if left:
        step.note = f"{len(copies) - len(left)} of {len(copies)}"
        return step
    known = {n.casefold() for n in grading.class_list}
    step.state, step.note = "done", _count(len(copies), "name")
    if known:
        # by number: this list is read while grading
        step.lines = [f"Copy {c}: that name isn't in the class list" for c, n in copies.items() if n.casefold() not in known]
        if step.lines:
            step.state = "look"
    return step


def _check(grading: Grading) -> Optional[Step]:
    from ..rubric._check import _current, check_path
    from ..assignments._record import sha256

    if grading.pattern is None or not any(c.source is not None for c in grading.choices):
        return None
    step = _step("check", covers=[grading.path(CHECKS)], help="Run each student's notebook and collect the values it "
                 "ends with. It runs their code on this computer. Only new and changed notebooks are run.")
    there = done = missing = 0
    for student, choice in grading.work():
        if choice.source is None:
            continue
        notebooks = grading.notebooks_of(student, choice)
        if not notebooks:
            missing += 1
            continue
        there += 1
        done += _current(check_path(grading.path(CHECKS), student, grading.checked_as(choice)), sha256(notebooks[0]),
                         grading.numbered)
    if not there:
        step.note = "no notebooks yet" if grading.students else _nobody(grading)
        return step
    if done == there:
        step.lines = list(grading.record.get("check", {}).get("warnings", []))
        step.state = "look" if step.lines else "done"
    elif done:
        step.state = "stale"
    step.note = (f"{done} of {there}" if done else _count(there, "notebook")) + (f", {missing} missing" if missing else "")
    return step


def _sheet(grading: Grading) -> Step:
    from ..rubric import score_rows
    from ..rubric._scores import read_score_sheet, rubric_text

    scores = grading.path(SCORES)
    step = _step("sheet", covers=[scores, grading.path(CODES), grading.path(KEY)],
                 help=f"Make {SCORES}, with a row for each item of the rubric and a column for each student; {CODES}, for "
                      f"comments on common mistakes; and {KEY}, the rubric to read beside them. When there are scores in "
                      "it, only students it doesn't have are added.")
    students = grading.students
    unbuilt = [c.name for c in grading.choices if not c.rubric.is_file()]
    if unbuilt:
        step.state, step.note = "problem", "the assignment isn't built"
        step.lines = [f"Build it first. There's no rubric for {', '.join(dict.fromkeys(unbuilt))}"]
        return step
    if not scores.is_file():
        step.note = _count(len(students), "student") if students else _nobody(grading)
        return step
    have = read_score_sheet(scores, score_rows(rubric_text(grading.rubric))).students
    new = [s for s in students if s not in have]
    if new:
        step.state, step.note = "stale", f"{len(new)} to add"
        step.lines = [f"Not in it: {', '.join(new)}"]
        return step
    return _made(grading, step, True) if grading.record.get("sheet") else _done(step, _count(len(have), "student"))


def _nobody(grading: Grading) -> str:
    """What a step waits for when there's nobody to grade yet"""
    return "needs the scans sorted" if grading.numbered else "no students yet"


def _done(step: Step, note: str) -> Step:
    step.state, step.note = "done", note
    return step


def _score(grading: Grading) -> Optional[Step]:
    if grading.pattern is None or not any(c.answers is not None and c.answers.is_file() for c in grading.choices):
        return None  # nothing to compare with
    step = _step("score", covers=[grading.path(CHECKS, "summary.csv")],
                 help="Compare each student's values with the solution's, and enter full points for the ones that agree in "
                      "the score sheet's blank cells, in green. It takes nothing off, and never changes your own entries. "
                      f"Close {SCORES} in Excel first.")
    if not grading.path(SCORES).is_file():
        step.note = "needs the score sheet"
        return step
    if not any(grading.path(CHECKS).glob("*.json")):
        step.note = "needs the checks"
        return step
    return _made(grading, step, "score" in grading.record)


def _combine(grading: Grading) -> Step:
    folder = grading.path(COMBINED)
    step = _step("combine", covers=[folder], help="Make a PDF of each student's work on each problem: their notebook, with "
                 "their scanned pages before each part. A PDF they exported themselves, with their hand work in it, is "
                 "used as it is. Only new and changed work is done.")
    before = grading.record.get("combine", {}).get("outputs", {})
    given = grading.given(grading.students)
    there = done = 0
    for student in grading.students:
        for choice in given.hands[student].choices if student in given.hands else ():
            how, files = combine_from(grading, student, choice)
            if how:
                name = combined_name(grading, student, choice)
                there += 1
                done += (folder / name).is_file() and before.get(name, {}).get("from") == grading.digest(*files)
    if not there:
        step.note = "nothing handed in yet" if grading.students else _nobody(grading)
        return step
    step.note = f"{done} of {there}" if done else f"{there} to make"
    if done == there:
        step.lines = list(grading.record.get("combine", {}).get("warnings", []))
        step.state = "look" if step.lines else "done"
    elif done:
        step.state = "stale"
    return step


def _packets(grading: Grading) -> Step:
    packets = grading.marked()
    step = _step("packets", covers=[grading.path(PACKETS)], help="Build a PDF for each problem with every student's work on "
                 "it, to mark on a tablet or on the screen, one problem at a time.")
    step.note = _count(len(packets), "packet") if packets else "" if any(grading.path(COMBINED).glob("*.pdf")) else \
        "needs each student's work combined"
    _made(grading, step, bool(packets))
    if step.state == "stale" and grading.marked_names():
        step.state, step.note = "look", "marked, but work has changed since"
        step.lines = ["Work handed in or checked after these were built isn't in them. They're marked, so they aren't "
                      "built again: mark that work by itself."]
        step.run = False
    return step


def _mark(grading: Grading) -> Step:
    packets = grading.marked()
    folder = grading.marked_folder or grading.path(PACKETS)
    step = _step("mark", run=False, open=[folder] if packets else [],
                 help=f"Write on the packets in {PACKETS} and save them there; or mark copies on a tablet, and put them "
                      f"in {MARKED}. Don't add or remove pages: they're matched to students by their number.")
    if not packets:
        step.note = "needs the packets"
        return step
    marked = grading.marked_names()
    step.note = f"{len(marked)} of {_count(len(packets), 'packet')}"
    step.state = "done" if len(marked) == len(packets) else "todo"
    return step


def _enter(grading: Grading) -> Step:
    from ..rubric import sheet_progress

    scores, codes = grading.path(SCORES), grading.path(CODES)
    step = _step("enter", run=False, help=f"Enter each item's points in {SCORES}, or a mistake's code on its problem's codes "
                 f"row (the codes are in {CODES}). A number on a part or a problem stands for all its items.")
    if not scores.is_file():
        step.note = "needs the score sheet"
        return step
    step.open = [p for p in (scores, codes, grading.path(KEY)) if p.is_file()]
    progress = sheet_progress(grading.rubric, scores, codes if codes.is_file() else None)
    step.note = str(progress)
    step.state = "done" if progress.complete else "todo"
    step.lines = [f"{problem}, some scores still to enter: {', '.join(who)}" for problem, who in progress.started.items()
                  if who]
    return step


def _fill(grading: Grading) -> Step:
    step = _step("fill", covers=[grading.path(RUBRICS), grading.path(TOTALS)],
                 help=f"Write each student's rubric with their scores and comments, and {TOTALS} with everyone's totals.")
    if not grading.path(SCORES).is_file():
        step.note = "needs the score sheet"
        return step
    return _made(grading, step, grading.path(TOTALS).is_file())


def _return(grading: Grading) -> Step:
    folder = grading.path(RETURN)
    step = _step("return", covers=[folder], help="Take the marked packets apart, and make a PDF for each student: their "
                 "rubric, then their marked work.")
    if not grading.marked():
        step.note = "needs the packets"
        return step
    if not grading.path(RUBRICS).is_dir():
        step.note = "needs the rubrics"
        return step
    return _made(grading, step, folder.is_dir())


def _link(grading: Grading) -> Optional[Step]:
    if not grading.numbered:
        return None
    step = _step("link", covers=[grading.path(NAMED_TOTALS), grading.path(NAMED_RETURN)],
                 help=f"Join the copies' numbers to the names: {NAMED_TOTALS}, and each student's PDF, with their cover, in "
                      f"{NAMED_RETURN}.")
    if not grading.path(RETURN).is_dir():
        step.note = "needs the PDFs to return"
        return step
    return _made(grading, step, grading.path(NAMED_TOTALS).is_file())


def status_text(folder: str | Path = ".") -> str:
    """:func:`status`, as the command line prints it"""
    grading = read_grading(folder.folder if isinstance(folder, Grading) else folder)
    lines = [f"{grading.name}, in {grading.folder}"]
    repository = in_repository(grading.folder)
    if repository:
        lines.append(f"Take care: this folder is in the repository {repository}, and holds student records")
    group = None
    for step in status(grading):
        if step.group != group:
            group = step.group
            lines += ["", GROUPS[group]]
        command = f"  ({step.id})" if step.run else ""
        lines.append(f"  [{STATES[step.state]}] {step.label}{command}" + (f": {step.note}" if step.note else ""))
        lines += [f"        - {line}" for line in step.lines]
    return "\n".join([*lines, "", "[x] done  [!] done, with something to check  [~] out of date  [?] something's wrong"])
