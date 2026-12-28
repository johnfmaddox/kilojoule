"""What each copy's student is handed, in a folder of its own (roadmap
feature 22, step 6)

``<name>-Handouts/48217/`` holds copy 48217's exam as a PDF and the
student version of each problem it was dealt, with the copy's number
typed in and the files the notebook reads. With a roster the folders are
named for the students and go beside the roster, as the copies do, since
names stay out of the course's files.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ._dealt import Hand

#: the folder, after the assignment's name
HANDOUTS_SUFFIX = "-Handouts"
#: the student version's line for the copy's number (COPY_CELL), in the notebook's JSON
_COPY_LINE = re.compile(r'(?<=")Copy = 0\b(?:\s*#[^"\\]*)?')


def folder_names(numbers: List[str], names: Optional[List[str]] = None) -> List[str]:
    """Each copy's folder: its number, or its student's name as a file
    name (with the number, for a name two students have)"""
    if not names:
        return list(numbers)
    clean = [re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)).strip(" .") for name in names]
    lower = [c.lower() for c in clean]
    return [c if c and lower.count(c.lower()) == 1 else f"{c} {number}".strip() for c, number in zip(clean, numbers)]


def write_handouts(folder: Path, base: str, numbers: List[str], hands: list[Hand], students: Dict[object, object],
                   names: Optional[List[str]] = None, copies_pdf: Optional[Path] = None,
                   labels: Tuple[str, ...] = (), checks: bool = False) -> Tuple[Path, List[str]]:
    """Write each copy's folder

    :param folder: where ``<base>-Handouts`` goes
    :param numbers: the copies' numbers, in printing order
    :param hands: what each was dealt (:class:`~._dealt.Hand` s)
    :param students: each choice's :class:`~._student.StudentExport`
    :param names: the students' names, with a roster
    :param copies_pdf: the numbered copies, to take each one's pages from
    :param labels: that PDF's page labels, one copy after another
    :param checks: include the answers' hashes, for the check cells
    :returns: ``(the folder, warnings)``
    """
    root, warnings = Path(folder) / f"{base}{HANDOUTS_SUFFIX}", []
    root.mkdir(parents=True, exist_ok=True)
    folders = folder_names(numbers, names)
    stale = 0
    for name, number, hand in zip(folders, numbers, hands):
        place = root / name
        place.mkdir(exist_ok=True)
        given = [c for c in hand.choices if c.source is not None]
        for choice in given:
            student = students.get(choice)
            if student is None:
                line = f"handouts: no student version of {choice.label}, so it's missing from them"
                warnings += [line] if line not in warnings else []
                continue
            to = place if len(given) == 1 else place / f"P{choice.number} {choice.name}"
            _copy_student(student, to, number, checks)
        if len(given) > 1:  # a problem it had in an earlier build
            mine = {f"P{c.number} {c.name}" for c in given}
            stale += any(p.is_dir() and re.match(r"P\d+ ", p.name) and p.name not in mine for p in place.iterdir())
    if copies_pdf is not None:
        warnings += _split_copies(Path(copies_pdf), [root / f / f"{base}.pdf" for f in folders], labels)
    old = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in folders)
    if old:
        shown = f"{len(old)} folder{'s' * (len(old) != 1)}" + ("" if names else f" ({', '.join(old[:5])}"
                                                               f"{', ...' if len(old) > 5 else ''})")
        warnings.append(f"handouts: {root.name} also has {shown} of an earlier build: delete what isn't handed out")
    if stale:
        warnings.append(f"handouts: {stale} of the folders also ha{'s' if stale == 1 else 've'} problems of an "
                        f"earlier build: delete {root.name} and build again")
    return root, warnings


def _copy_student(student, to: Path, number: str, checks: bool) -> None:
    """Copy a student version and its files, with the copy's number typed in"""
    from ..rubric._answers import STUDENT_HASHES as HASH_FILE

    source = student.path.parent
    to.mkdir(parents=True, exist_ok=True)
    text = student.path.read_bytes().decode("utf-8")
    text = _COPY_LINE.sub(f"Copy = {number}  # your exam's copy number", text)
    (to / student.path.name).write_bytes(text.encode("utf-8"))
    hashes = source / HASH_FILE
    if not checks:
        (to / HASH_FILE).unlink(missing_ok=True)
    for file in [*(Path(f) for f in student.files), *([hashes] if checks else [])]:
        file = file if file.is_absolute() else source / file
        if not file.is_file() or not file.is_relative_to(source) or file.name == HASH_FILE and not checks:
            continue
        target = to / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)


def _split_copies(pdf: Path, outputs: List[Path], labels) -> List[str]:
    """Each copy's pages of the numbered copies as a PDF of its own"""
    try:
        import pypdf
    except ImportError:
        return ["handouts: each copy's PDF needs pypdf: pip install kilojoule[grading]"]
    starts = [i for i, label in enumerate(labels) if label == "Cover"]
    reader = pypdf.PdfReader(pdf)
    if len(starts) != len(outputs) or len(reader.pages) != len(labels):
        return [f"handouts: the copies' pages in {pdf.name} can't be told apart, so their folders have no PDFs"]
    for output, first, end in zip(outputs, starts, starts[1:] + [len(labels)]):
        writer = pypdf.PdfWriter()
        writer.append(reader, pages=(first, end), import_outline=False)
        for i in range(end - first):
            writer.set_page_label(i, i, prefix=labels[first + i])
        writer.write(output)
    return []
