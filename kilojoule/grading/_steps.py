"""What each grading step does (:func:`run`)"""

from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

from ..assignments._record import sha256
from ._folder import (CHECKS, CODES, COMBINED, KEY, MARKED, NAMED_RETURN, NAMED_TOTALS, PACKETS, RETURN, RUBRICS, SCORES,
                      SORTED, TOTALS, Done, Grading, GradingError, read_grading)

if TYPE_CHECKING:
    from ..assignments._dealt import Choice


def run(step: str, folder: str | Path | Grading = ".", **options: Any) -> Done:
    """Do one step of grading::

        from kilojoule.grading import run
        done = run("sort", "HW 3")     # the scans in HW 3/Scans, each student's pages put in order
        print(done.report())           # Sorted 2 scans into 2 worksheets in Sorted
        print(run("sheet", "HW 3").report())    # Made Scores.xlsx for 2 students

    :param step: the step's name, one of :data:`STEPS`
    :param folder: the grading folder
    :param **options: ``again=True``, for ``check`` and ``combine``, does
        them for everyone, not only what's new; ``tell=`` is a function
        that's given a line about each student as their work is begun;
        ``jobs=``, for ``combine``, is how many to export at once
    :returns: what the step did
    :raises GradingError: if it can't be done yet; the message says what's
        missing
    """
    if step not in STEPS:
        raise ValueError(f"There's no step {step!r}: {', '.join(STEPS)}")
    grading = read_grading(folder.folder if isinstance(folder, Grading) else folder)
    try:
        done = STEPS[step](grading, **options)
    except PermissionError as error:
        if error.filename:
            name = Path(error.filename).name
            raise GradingError(f"Can't write {name}. If it's open in another program, close it there first.") from None
        raise GradingError(str(error)) from None
    except (ValueError, OSError, KeyError) as error:
        if isinstance(error, GradingError):
            raise
        raise GradingError(_here(grading, str(error.args[0] if isinstance(error, KeyError) else error))) from error
    done.warnings = [_here(grading, w) for w in dict.fromkeys(done.warnings)]
    return done


def _here(grading: Grading, text: str) -> str:
    """`text` with paths in the grading folder as from there"""
    for folder in {f"{grading.folder}{os.sep}", f"{grading.folder.as_posix()}/"}:
        text = text.replace(folder, "")
    return text


def _count(n: int, what: str, many: str = "") -> str:
    return f"{n} {what if n == 1 else many or what + 's'}"


def _need_scores(grading: Grading) -> Path:
    scores = grading.path(SCORES)
    if not scores.is_file():
        raise GradingError(f"There's no {SCORES} yet: make the score sheet first")
    return scores


def _not_open(scores: Path) -> None:
    if scores.with_name(f"~${scores.name}").exists():
        raise GradingError(f"{scores.name} is open in Excel. Save and close it there first: what's entered would be "
                           "lost otherwise.")


# ------------------------------------------------------------ the scans


def _sort(grading: Grading) -> Done:
    """Sort the scanned worksheets by their codes"""
    from ..assignments import sort_scans

    scans = grading.scan_files()
    where = os.path.relpath(grading.scans, grading.folder) if grading.scans.drive == grading.folder.drive else grading.scans
    if not scans:
        raise GradingError(f"There are no scans: put the PDFs in {where}")
    if not grading.map.is_file():
        raise GradingError(f"{grading.map.name} isn't there: it says what each page of the worksheet is, and is made "
                           "when the worksheet is")
    before = grading.record.get("sort", {})
    inputs = grading.inputs("sort")
    folder = grading.path(SORTED)
    # one renamed since, to the student's name (a stack's come out numbered)
    renamed = {}
    if before.get("inputs") == inputs and not grading.numbered and folder.is_dir():
        now = {sha256(p): p for p in folder.glob("*.pdf")}
        renamed = {name: now[digest] for name, digest in before.get("outputs", {}).items()
                   if not (folder / name).exists() and digest in now}
    result = sort_scans(scans, grading.map, folder, stack=grading.stack)
    made = {s.path.name: s.path for s in result.sorted if s.path}
    if result.covers:
        made[result.covers.name] = result.covers
    for name, digest in before.get("outputs", {}).items():  # from scans that aren't there now
        if name not in made and sha256(folder / name) == digest:
            (folder / name).unlink()
    outputs = {name: sha256(path) for name, path in made.items()}
    for name, target in renamed.items():
        if name in made:
            os.replace(made[name], target)
    warnings = list(result.warnings)
    for s in result.sorted:
        name = s.path.stem if s.path else ""
        if s.missing:
            warnings.append(f"{name}: missing {', '.join(s.missing)}")
        warnings += [f"{name}: {w}" for w in s.warnings]
        if s.copy and s.cover is None:
            warnings.append(f"{name}: no cover")
        for p in ([s.cover] if s.cover else []) + s.pages:
            if p.guessed:
                warnings.append(f"{name}: {p.where()} is taken for {'the cover' if p is s.cover else p.label}, as its "
                                "code didn't read")
            if p.copy_from == "neighbors":
                warnings.append(f"{name}: {p.where()} is taken for copy {p.copy} from the pages scanned next to it")
    if result.unscanned:
        warnings.append(f"{_count(len(result.unscanned), 'copy', 'copies')} printed but not scanned: "
                        f"{', '.join(result.unscanned)}")
    fresh = read_grading(grading.folder)
    if not fresh.numbered and fresh.class_list:
        matched = {p for s in fresh.class_list for p in fresh.scans_of(s)}
        strays = sorted(p.name for p in folder.glob("*.pdf") if p not in matched)
        if strays:
            warnings.append(f"Not a student's name, so nobody's: {', '.join(strays)}. Rename them in {SORTED}")
    count = len([s for s in result.sorted if s.copy or not any(p.copy for p in s.pages)])
    said = f"Sorted {_count(len(scans), 'scan')} into {_count(count, 'worksheet')} in {SORTED}"
    if fresh.numbered and any(not name for name in fresh.copies.values()):
        said += f". Next, type the names in {fresh.covers_list.name}, from covers.pdf"
    return grading.note("sort", inputs, Done(said, warnings), outputs=outputs)


# ------------------------------------------------------------ the notebooks


def _check(grading: Grading, again: bool = False, tell: Callable[[str], None] = lambda line: None) -> Done:
    """Run each student's notebook and collect its values"""
    from ..rubric import check_submissions
    from ..rubric._check import CheckResult

    if grading.pattern is None:
        raise GradingError("notebooks = false in grading.toml: there are none to check")
    students, warnings = grading.need_students(), []
    left = [s for s in students if grading.numbered and not grading.copies[s]]
    if left:
        warnings.append(f"Without a name in {grading.covers_list.name} yet, so looked for only by the copy number "
                        f"typed in the notebook: {', '.join(left)}")
    if not any(c.source is not None for c in grading.choices):
        raise GradingError("None of the problems has a notebook")
    result, given = CheckResult(), grading.given(students)
    for n, student in enumerate(students, start=1):
        if student not in given.hands:
            warnings.append(f"{student}: not one of the copies made")
            continue
        tell(f"{student} ({n} of {len(students)})")
        one = check_submissions([student], notebook=grading.pattern, output=grading.path(CHECKS), again=again,
                                timeout=grading.timeout, dealt=given, copies=grading.copies if grading.numbered else None)
        for name in ("written", "current", "missing", "warnings"):
            getattr(result, name).extend(getattr(one, name))
    if not result.written and not result.current:
        raise GradingError(f"No notebooks match {grading.notebooks}: put them there, or change notebooks in grading.toml")
    said = f"Ran {_count(len(result.written), 'notebook')}"
    if result.current:
        said += f"; {len(result.current)} checked before"
    wrong = [c for c in result.written if c.errors]
    if wrong:
        said += f"; {_count(len(wrong), 'notebook')} raised errors"
    warnings += result.warnings
    if result.missing:
        warnings.append(f"No notebook from {_count(len(result.missing), 'student and problem', 'students and problems')}: "
                        + "; ".join(f"{s}, {p}" for s, p in result.missing))
    return grading.note("check", {}, Done(said, warnings))


# ------------------------------------------------------------ the score sheet


def _sheet(grading: Grading) -> Done:
    """Make the score sheet, or add the students it doesn't have"""
    from ..rubric import add_students, write_score_sheet
    from ..rubric._scores import _sheet_has_entries

    students = grading.need_students()
    scores = grading.path(SCORES)
    _not_open(scores)
    warnings: List[str] = []
    if scores.is_file() and _sheet_has_entries(scores):
        added = add_students(grading.rubric, students, scores)
        said = f"Added {', '.join(added)} to {SCORES}" if added else f"{SCORES} has everyone already"
    else:
        try:
            write_score_sheet(grading.rubric, students, scores, codes=grading.path(CODES), key=grading.path(KEY))
        except RuntimeError as error:  # the sheet is written by then
            warnings.append(f"{KEY}, the rubric to read beside the sheet, wasn't made: {error}")
        said = f"Made {SCORES} for {_count(len(students), 'student')}"
        added = students
    if added:
        grading.record.pop("score", None)  # there are blank cells to score
    return grading.note("sheet", {}, Done(said, warnings))


def _score(grading: Grading) -> Done:
    """Score what's answered correctly, in the sheet's blank cells"""
    from ..rubric import score_checks

    scores = _need_scores(grading)
    _not_open(scores)
    if not grading.path(CHECKS).is_dir():
        raise GradingError("Nothing is checked yet: run the notebooks first")
    inputs = grading.inputs("score")
    result = score_checks(grading.rubric, scores, checks=grading.path(CHECKS))
    said = f"Scored {_count(result.filled, 'item')} in {SCORES}"
    also = [f"{result.kept} scored before" if result.kept else "", f"{result.cleared} cleared" if result.cleared else ""]
    if any(also):
        said += f" ({', '.join(a for a in also if a)})"
    return grading.note("score", inputs, Done(said, result.warnings))


# ------------------------------------------------------------ the packets


def combined_name(grading: Grading, student: str, choice: Choice) -> str:
    return f"{student}-{grading.label(choice)}.pdf"


def combine_from(grading: Grading, student: str, choice: Choice) -> Tuple[str, List[Path]]:
    """How a student's PDF for a problem is made, and from which files:
    ``export`` (the notebook, and their scan when there's one), ``own``
    (the PDF they exported), ``scan`` (its pages), or ``""``: there's
    nothing"""
    notebooks = grading.notebooks_of(student, choice)[:1]
    scans = grading.scans_of(student)[:1]
    if notebooks and not scans:
        own = grading.own_pdf(student, choice, notebooks)
        if own is not None:
            return "own", [own]
    if notebooks:
        return "export", notebooks + scans
    return ("scan", scans) if scans else ("", [])


def _combine(grading: Grading, again: bool = False, tell: Callable[[str], None] = lambda line: None,
             jobs: Optional[int] = None) -> Done:
    """Make each student's PDF for each problem: their notebook with their
    hand work"""
    from ..rubric._exporting import export_all
    from ..rubric._packets import plan_exports

    students = grading.need_students()
    given = grading.given(students)
    folder = grading.path(COMBINED)
    folder.mkdir(exist_ok=True)
    before = grading.record.get("combine", {}).get("outputs", {})
    outputs, warnings, made, kept, nothing = {}, [], 0, 0, []
    wanted, exports = {}, []

    def record(name: str, sources, said: List[str]) -> None:
        outputs[name] = {"from": sources, "warnings": said}
        # after each one: exporting a class takes a while, and may be stopped
        so_far = [w for o in outputs.values() for w in o.get("warnings", [])]
        grading.note("combine", {}, Done("", warnings + so_far), outputs={**before, **outputs})

    for n, student in enumerate(students, start=1):
        if student not in given.hands:
            warnings.append(f"{student}: not one of the copies made")
            continue
        for choice in given.hand(student).choices:
            how, files = combine_from(grading, student, choice)
            if not how:
                nothing.append(f"{student}, {grading.label(choice)}")
                continue
            name = combined_name(grading, student, choice)
            out, sources = folder / name, grading.digest(*files)
            wanted[name] = None  # in order
            if not again and out.is_file() and before.get(name, {}).get("from") == sources:
                outputs[name] = before[name]
                kept += 1
                continue
            line = f"{student}, {grading.label(choice)} (student {n} of {len(students)})"
            if how == "export":
                items, said = plan_exports(
                    [student], [grading.checked_as(choice)], grading.pattern,
                    glob.escape(str(files[1])) if len(files) > 1 else None, out, dealt=given,
                    copies={student: grading.copies[student]} if grading.numbered else None)
                exports += [(item, name, sources, said, line) for item in items]
                if not items:
                    del wanted[name]
                    warnings += said
                continue
            tell(line)
            said = []
            if how == "own":
                shutil.copyfile(files[0], out)
            else:
                if choice.source is not None and grading.pattern is not None:
                    said.append(f"{student}, {grading.label(choice)}: no notebook, only their scan")
                if not _scan_pages(files[0], given.hand(student), choice, out):
                    nothing.append(f"{student}, {grading.label(choice)}")
                    del wanted[name]
                    continue
            made += 1
            record(name, sources, said)
    # once every notebook is found: exporting writes files beside them
    for event, i, shown, ok in export_all([item for item, *_ in exports], jobs):
        _, name, sources, said, line = exports[i]
        if event == "begun":
            tell(line)
        elif ok:
            made += 1
            record(name, sources, said + shown)
        else:
            del wanted[name]
            warnings += said + shown
    outputs = {name: outputs[name] for name in wanted}
    warnings += [w for o in outputs.values() for w in o.get("warnings", [])]
    for name in set(before) - set(wanted):  # from work that isn't there now
        (folder / name).unlink(missing_ok=True)
    if nothing:
        warnings.append(f"Nothing handed in: {'; '.join(nothing)}")
    said = f"Made {_count(made, 'PDF')} in {COMBINED}" + (f"; {kept} had not changed" if kept else "")
    return grading.note("combine", {}, Done(said, warnings), outputs=outputs)


def _scan_pages(scan: Path, hand, choice, out: Path) -> bool:
    """Write a problem's pages of a sorted scan; ``False`` if it has none"""
    import pypdf

    from ..rubric._packets import _pages_by_label

    reader = pypdf.PdfReader(str(scan))
    if len(hand.choices) == 1:
        pages = list(range(len(reader.pages)))
    else:
        found = _pages_by_label([scan], lambda _: reader, hand, [f"P{c.number}" for c in hand.choices])
        pages = [i for _, i in found[f"P{choice.number}"]]
    if not pages:
        return False
    writer = pypdf.PdfWriter()
    writer.append(reader, pages=pages, import_outline=False)
    writer.add_outline_item(title="Hand work", page_number=0)
    with open(out, "wb") as f:
        writer.write(f)
    return True


def _packets(grading: Grading) -> Done:
    """Build a PDF for each problem with every student's work on it"""
    from ..rubric import build_grading_packets

    students = grading.need_students()
    if not any(grading.path(COMBINED).glob("*.pdf")):
        raise GradingError("There's nothing to put in them yet: combine each student's work first")
    marked = grading.marked_names()
    if marked:
        raise GradingError(f"{', '.join(marked)} {'has' if len(marked) == 1 else 'have'} marks already, whose pages "
                           f"are matched to students by these packets. To start over, move {PACKETS} and "
                           f"{MARKED} somewhere else first.")
    given = grading.given(students)
    students = [s for s in students if s in given.hands]
    checks = grading.path(CHECKS)
    inputs = grading.inputs("packets")
    result = build_grading_packets(
        students, grading.labels, grading.path(PACKETS), combined=grading.path(COMBINED, "{student}-{problem}.pdf"),
        checks=checks / "{student}-{problem}-Checks.pdf" if any(checks.glob("*-Checks.pdf")) else None, dealt=given)
    made = {p.name for p in result.files}
    for name in grading.record.get("packets", {}).get("outputs", {}):
        if name not in made:
            grading.path(PACKETS, name).unlink(missing_ok=True)
    said = (f"Built {_count(len(result.files), 'packet')} in {PACKETS}. Mark them there, or put the marked copies in "
            f"{MARKED}")
    return grading.note("packets", inputs, Done(said, result.warnings),
                        outputs={p.name: sha256(p) for p in result.files})


# ------------------------------------------------------------ giving it back


def _fill(grading: Grading) -> Done:
    """Fill in each student's rubric from the score sheet"""
    from ..rubric import fill_rubrics

    scores = _need_scores(grading)
    inputs = grading.inputs("fill")
    codes = grading.path(CODES)
    result = fill_rubrics(grading.rubric, scores, grading.path(RUBRICS, "{student}-Rubric.md"),
                          codes=codes if codes.is_file() else None, pdf=True, totals=grading.path(TOTALS))
    warnings = list(result.warnings)
    if scores.with_name(f"~${scores.name}").exists():
        warnings.append(f"{SCORES} is open in Excel: these are its scores as last saved")
    left = [s.student for s in result.students if not s.graded]
    if left:
        warnings.append(f"Not graded yet: {', '.join(left)}")
    for s in result.students:
        warnings += [f"{s.student}: {w}" for w in s.render_warnings] if s.graded else []
    said = f"Filled in {_count(len(result.students), 'rubric')} in {RUBRICS}, and {TOTALS}"
    return grading.note("fill", inputs, Done(said, warnings))


def _return(grading: Grading) -> Done:
    """Put each student's PDF together: their rubric, then their marked work"""
    from ..rubric import split_grading_packets

    packets = grading.marked()
    if not packets:
        raise GradingError("There are no packets yet: build them first")
    if not grading.path(RUBRICS).is_dir():
        raise GradingError("No rubrics are filled in yet: fill them in first")
    lost = [name for name, copy in packets.items() if copy is None]
    if lost:
        raise GradingError(f"{', '.join(lost)} {'is' if len(lost) == 1 else 'are'} not in {MARKED}. Put the marked copy "
                           f"there, or the one from {PACKETS} if there's nothing to mark on it.")
    marked = grading.marked_names()
    inputs = grading.inputs("return")
    result = split_grading_packets(grading.path(PACKETS), grading.path(RETURN, "{student}.pdf"),
                                   marked_dir=grading.marked_folder,
                                   prepend=grading.path(RUBRICS, "{student}-Rubric.pdf"))
    warnings = [f"{name} has no marks on it" for name in packets if name not in marked] + result.warnings
    return grading.note("return", inputs, Done(f"Made {_count(len(result.files), 'PDF')} in {RETURN}", warnings))


def _link(grading: Grading) -> Done:
    """Join the copies' numbers to the names again"""
    from ..rubric import link_scores

    if not grading.numbered:
        raise GradingError("These aren't numbered copies: everything has the students' names already")
    if not grading.path(TOTALS).is_file() or not grading.path(RETURN).is_dir():
        raise GradingError("Fill in the rubrics and make the PDFs to return first")
    inputs = grading.inputs("link")
    covers = grading.path(SORTED, "covers.pdf")
    result = link_scores(grading.covers_list, totals=grading.path(TOTALS), output=grading.path(NAMED_TOTALS),
                         files={grading.path(RETURN, "{student}.pdf"): grading.path(NAMED_RETURN, "{name}.pdf")},
                         covers_pdf=covers if covers.is_file() else None)
    pdfs = sum(p.suffix.lower() == ".pdf" for p in result.written)
    return grading.note("link", inputs, Done(f"Made {NAMED_TOTALS} and {_count(pdfs, 'PDF')} in {NAMED_RETURN}",
                                             result.warnings))


#: each step's name and what does it, in order
STEPS: Dict[str, Callable[..., Done]] = {
    "sort": _sort, "check": _check, "sheet": _sheet, "score": _score, "combine": _combine, "packets": _packets,
    "fill": _fill, "return": _return, "link": _link,
}
