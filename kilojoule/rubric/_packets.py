"""Grading packets: one PDF per problem holding every student's work on it,
for grading a problem at a time, and splitting the marked packets back into
one PDF per student

Needs the ``pypdf`` package (``pip install kilojoule[grading]``).
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    import pypdf
    from ..assignments._dealt import Dealt

PACKET_INDEX = "grading-packets.json"
BUILT_BY = "kilojoule.build_grading_packets"
_STAMP_FONT = "KjStamp"


def _pypdf():
    try:
        import pypdf
    except ImportError as err:
        raise ImportError(
            "Grading packets need the pypdf package: pip install pypdf "
            "(or pip install kilojoule[grading])"
        ) from err
    return pypdf


def _fill(pattern, **fields):
    text = str(pattern)
    for key, value in fields.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def _matches(pattern, **fields):
    """Files matching `pattern` with ``{student}``/``{problem}`` filled in
    (glob wildcards allowed), sorted by name"""
    escaped = {k: glob.escape(str(v)) for k, v in fields.items()}
    return sorted(p for p in map(Path, glob.glob(_fill(pattern, **escaped))) if not _working_file(p))


def _working_file(path) -> bool:
    """Whether a file is one an export makes beside a notebook, left by
    one that was stopped"""
    return path.name.startswith(".kj-copy-") or ".pdf-export-" in path.name


def _pdf_text(text):
    """`text` as a PDF string literal in the standard fonts' WinAnsi encoding"""
    data = text.encode("cp1252", errors="replace")
    return b"(" + data.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def _fonts(**fonts):
    """A page /Resources dictionary with the standard `fonts`, given as
    resource name -> base font, e.g. ``KjStamp="Helvetica"``"""
    from pypdf.generic import DictionaryObject, NameObject

    def font(base):
        return DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/" + base),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        })

    return DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/" + k): font(v) for k, v in fonts.items()})
    })


def _content(data):
    from pypdf.generic import DecodedStreamObject

    content = DecodedStreamObject()
    content.set_data(data)
    return content


def stamp_page(page: pypdf.PageObject, text: str) -> None:
    """Write `text` small and gray across the top of `page`, above its
    margin, as page content (so it survives being annotated and exported)"""
    pypdf = _pypdf()
    from pypdf.generic import NameObject

    if page.rotation:
        page.transfer_rotation_to_content()
    box = page.cropbox
    width, height = float(box.width), float(box.height)
    stamp = pypdf.PageObject.create_blank_page(width=width, height=height)
    stamp[NameObject("/Resources")] = _fonts(**{_STAMP_FONT: "Helvetica"})
    stamp.replace_contents(_content(
        b"q 0.35 g BT /%s 8 Tf %.2f %.2f Td %s Tj ET Q"
        % (_STAMP_FONT.encode(), 36.0, height - 16.0, _pdf_text(text))
    ))
    page.merge_transformed_page(stamp, pypdf.Transformation().translate(float(box.left), float(box.bottom)))


# Contents pages: letter size, two columns, a section per student with a
# subsection per source (paper, code)
_LETTER = (612.0, 792.0)
_MARGIN = 54.0
_COLUMNS = 2
_COLUMN_GAP = 24.0
_TITLE_DEPTH = 62.0  # top margin to the first section's baseline on page 1
_SECTION_SIZE, _SECTION_LEAD = 11.0, 15.0
_SUB_SIZE, _SUB_LEAD = 10.0, 13.0
_SUB_INDENT = 14.0
_SECTION_GAP = 8.0


@dataclass
class _Section:
    """A student's entry in a packet's contents. Pages count from 0 in the
    packet; `subsections` are (title, first page, page count), and a count
    of 0 means there's nothing to link to."""

    title: str
    first: int
    subsections: list


def _contents_layout(n_sections, n_subsections):
    """Where each section of the contents starts, as (page, x, baseline),
    filling the columns top to bottom without splitting a section; and the
    number of pages and the column width

    :param n_subsections: each section's number of subsections, or one
        number for all of them
    """
    width, height = _LETTER
    column_width = (width - 2 * _MARGIN - (_COLUMNS - 1) * _COLUMN_GAP) / _COLUMNS
    counts = [n_subsections] * n_sections if isinstance(n_subsections, int) else list(n_subsections)

    def top(page):
        return height - _MARGIN - (_TITLE_DEPTH if page == 0 else _SECTION_SIZE)

    slots, page, column, y = [], 0, 0, top(0)
    for n in counts:
        depth = (_SECTION_LEAD + (n - 1) * _SUB_LEAD) if n else 0.0
        step = _SECTION_LEAD + n * _SUB_LEAD + _SECTION_GAP
        if y - depth < _MARGIN:
            page, column = (page + 1, 0) if column + 1 == _COLUMNS else (page, column + 1)
            y = top(page)
        slots.append((page, _MARGIN + column * (column_width + _COLUMN_GAP), y))
        y -= step
    return slots, page + 1, column_width


def _show(font, size, x, y, text, gray=0.0):
    return b"%.2f g BT /%s %g Tf %.2f %.2f Td %s Tj ET" % (gray, font.encode(), size, x, y, _pdf_text(text))


def _right_aligned(font, size, right, y, text, gray=0.0):
    # only page numbers, en dashes and (not bold) "none" are right-aligned,
    # and those characters are all 0.556 em wide in Helvetica
    return _show(font, size, right - 0.556 * size * len(text), y, text, gray)


def _bold_width(text, size):
    """Width of `text` in Helvetica-Bold, from pypdf's copy of the font
    metrics when it has one, otherwise a generous estimate"""
    try:
        from pypdf._codecs.core_font_metrics import CORE_FONT_METRICS

        widths = CORE_FONT_METRICS["Helvetica-Bold"].character_widths
    except (ImportError, KeyError, AttributeError):
        return 0.75 * size * len(text)
    return size / 1000 * sum(widths.get(c, widths.get("default", 750)) for c in text)


def _page_range(first, count):
    return str(first + 1) if count == 1 else f"{first + 1}–{first + count}"


def _add_contents(writer, layout, title, subtitle, sections):
    """Add contents pages for `sections` to `writer` (which should be empty,
    so they come first) and return the links to add once the pages they
    point to exist, as (contents page, rect, target page)"""
    from pypdf.generic import NameObject

    slots, n_pages, column_width = layout
    width, height = _LETTER
    ops = [[] for _ in range(n_pages)]
    links = []
    ops[0].append(_show("Bold", 16, _MARGIN, height - _MARGIN - 16, title))
    ops[0].append(_show("Regular", 10, _MARGIN, height - _MARGIN - 32, subtitle, gray=0.4))
    for section, (page, x, y) in zip(sections, slots):
        right = x + column_width
        number = str(section.first + 1)
        room = column_width - 0.556 * _SECTION_SIZE * (len(number) + 1)
        width = _bold_width(section.title, _SECTION_SIZE)
        size = _SECTION_SIZE if width <= room else round(_SECTION_SIZE * room / width, 2)
        ops[page].append(_show("Bold", size, x, y, section.title))  # smaller if too long
        ops[page].append(_right_aligned("Bold", _SECTION_SIZE, right, y, number))
        links.append((page, (x, y - 4, right, y + _SECTION_SIZE), section.first))
        y -= _SECTION_LEAD
        for sub_title, first, count in section.subsections:
            ops[page].append(_show("Regular", _SUB_SIZE, x + _SUB_INDENT, y, sub_title))
            if count:
                ops[page].append(_right_aligned("Regular", _SUB_SIZE, right, y, _page_range(first, count)))
                links.append((page, (x, y - 3.5, right, y + _SUB_LEAD - 3.5), first))
            else:
                ops[page].append(_right_aligned("Regular", _SUB_SIZE, right, y, "none", gray=0.5))
            y -= _SUB_LEAD
    for page_ops in ops:
        page = writer.add_blank_page(*_LETTER)
        page[NameObject("/Resources")] = _fonts(Regular="Helvetica", Bold="Helvetica-Bold")
        page.replace_contents(_content(b"\n".join(page_ops)))
    return links


@dataclass
class PacketResult:
    """What :func:`build_grading_packets` or :func:`split_grading_packets`
    wrote, and anything to check"""

    files: List[Path]
    warnings: List[str] = field(default_factory=list)

    def report(self) -> str:
        lines = [f"Wrote {len(self.files)} PDF{'s' if len(self.files) != 1 else ''}"]
        lines += [f"  {f}" for f in self.files]
        if self.warnings:
            lines.append("Check:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


def _parts(reader, offset):
    """The parts of a combined PDF (hand work and code), from its
    bookmarks: ``(title, first page, count)`` for each bookmark that
    starts with a part label, ``(a)``, or ``Hand work``, and the
    notebook's first heading (``Notebook``), with pages counted from
    `offset`"""
    import re

    marks, others = [], []

    def walk(items):
        for item in items:
            if isinstance(item, list):
                walk(item)
                continue
            title = str(item.title).strip()
            try:
                page = reader.get_destination_page_number(item)
            except Exception:
                continue
            if re.match(r"^(Hand work\b|\(\w{1,4}\))", title):
                marks.append((page, title))
            else:
                others.append(page)

    try:
        walk(reader.outline)
    except Exception:
        return []
    # where the notebook itself starts, after hand work placed before it
    if others and min(others) not in {page for page, _ in marks}:
        marks.append((min(others), "Notebook"))
    marks.sort(key=lambda m: m[0])
    total = len(reader.pages)
    parts = []
    for k, (page, title) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else total
        short = title if len(title) <= 40 else title[:39] + "…"
        parts.append((short, offset + page, max(end - page, 1 if page < total else 0)))
    return parts


def build_grading_packets(students: list[str], problems: list[str], output_dir: str | Path, paper: str | None = None,
                          code: str | None = None, paper_pages: list[int] | None = None, title_pages: int = 0,
                          combined: str | Path | None = None, checks: str | Path | None = None,
                          dealt: str | Path | Dealt | None = None, by_version: bool = True) -> PacketResult:
    """Build one PDF per problem with every student's work on it, so a
    problem can be graded for the whole class before moving to the next

    Each student's section of a packet holds their paper pages for that
    problem, then their notebook PDF for it. Every page is stamped at the
    top with the student's name and the problem. A student with nothing for
    a problem gets a page saying so, so every student appears in every
    packet. Title pages aren't included; :func:`split_grading_packets` puts
    them back.

    Each packet starts with a contents page listing every student, with
    "Paper" and "Code" under each and their page numbers; every line is a
    link to its pages. The bookmarks (a PDF reader's contents panel) have
    the same sections.

    File patterns use ``{student}`` and ``{problem}``, and may use glob
    wildcards; all matching files are used, in name order. Note that
    ``{student}*.pdf`` for ``Doe, Jan`` also matches ``Doe, Janet.pdf``.

    :param students: student names, in the order to grade them
    :param problems: problem names, used for ``{problem}`` and in the packet
        names (``<problem>-Grading.pdf``)
    :param output_dir: folder for the packets and their page index
        (``grading-packets.json``, used to split them back up)
    :param paper: pattern for each student's scanned paper exam, e.g.
        ``"Paper_Submissions/{student}*.pdf"`` (Default value = None)
    :param code: pattern for each student's notebook PDF for a problem,
        e.g. ``"Code_PDFs/{student}-{problem}-code.pdf"`` (Default value = None)
    :param paper_pages: pages each problem takes in the printed exam, in
        problem order, e.g. ``[4, 5]`` (Default value = None: with one
        problem, every page after the title pages; with `dealt`, by the
        sorted scans' page labels, ``P1 (a)``)
    :param title_pages: pages before the first problem in the printed exam
        (Default value = 0)
    :param combined: pattern for each student's combined PDF for a problem,
        the notebook exported with their hand work
        (``export_pdf(handwork=...)``), e.g.
        ``"Combined/{student}-{problem}.pdf"``. It replaces `paper` and
        `code`: each student's section lists the PDF's parts, from its
        bookmarks ("Hand work (a)", "(a) …") (Default value = None)
    :param checks: pattern for each student's Checks page for a problem,
        which :func:`score_checks` writes, e.g.
        ``"Checks/{student}-{problem}-Checks.pdf"``: it goes first in their
        section, for the grader, and :func:`split_grading_packets` leaves
        it out of what goes back to them (Default value = None)
    :param dealt: for numbered copies with different versions or problems
        (roadmap D134): the assignment file, or its page map. Each copy's
        header and contents line then name its version; a problem's packet
        has only the copies that were dealt it. `problems` may be the
        problems' names, IDs or numbers (``"P1"``: whichever problem 1 a
        copy has) (Default value = None)
    :param by_version: with `dealt`, order each packet by version, so
        copies graded with the same key come together; ``False`` keeps the
        order of `students` (Default value = True)
    :returns: a :class:`PacketResult`; its warnings list students with no
        paper or notebook PDF, and paper scans with an unexpected page count
        (their pages all go in every problem's packet, to be safe)
    """
    pypdf = _pypdf()
    from pypdf.annotations import Link

    from ..assignments._dealt import as_dealt

    students = [str(s) for s in students]
    problems = [str(p) for p in problems]
    if combined and (paper or code):
        raise ValueError("combined replaces paper and code: each combined PDF holds a student's hand work "
                         "and notebook for a problem")
    if paper_pages is None and paper and len(problems) > 1 and dealt is None:
        raise ValueError("paper_pages is needed to divide the paper exam among the problems")
    if paper_pages is not None and len(paper_pages) != len(problems):
        raise ValueError(f"paper_pages has {len(paper_pages)} entries for {len(problems)} problems")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dealt = as_dealt(dealt)
    has = _dealt_choices(dealt, students, problems)
    warnings = []
    # student -> problem -> {"paper": [...], "code": [...]} of (reader, page index)
    pages = {}
    whole_scan = set()  # students whose every paper page goes in every packet
    paper_files = {}
    readers = {}

    def reader(path):
        if path not in readers:
            readers[path] = pypdf.PdfReader(str(path))
        return readers[path]

    parts = {}  # (student, problem) -> the combined PDF's parts
    for student in students:
        pages[student] = {p: {"checks": [], "paper": [], "code": [], "work": []} for p in problems}
        files = _matches(paper, student=student) if paper else []
        paper_files[student] = [str(f.resolve()) for f in files]
        if paper and not files:
            warnings.append(f"{student}: no paper exam matches {_fill(paper, student=student)}")
        scan = [(reader(f), i) for f in files for i in range(len(reader(f).pages))]
        body = scan[title_pages:]
        if files and paper_pages is not None:
            expected = title_pages + sum(paper_pages)
            if len(scan) != expected:
                warnings.append(
                    f"{student}: paper exam has {len(scan)} pages, not {expected}, so all of its "
                    "pages after the title pages go in every problem's packet"
                )
                whole_scan.add(student)
                for p in problems:
                    pages[student][p]["paper"] += body
            else:
                start = 0
                for p, n in zip(problems, paper_pages):
                    pages[student][p]["paper"] += body[start:start + n]
                    start += n
        elif files and has is not None:
            for p, found in _pages_by_label(files, reader, dealt.hand(student), problems).items():
                pages[student][p]["paper"] += found
        elif files:
            pages[student][problems[0]]["paper"] += body
        for p in problems:
            if has is not None and (student, p) not in has:
                continue  # not one of this copy's problems
            names = [p]
            if has is not None:  # the checks may go by the problem's name, its ID or its number
                hand = dealt.hand(student)
                names += hand.names(hand.choice(p))
            found = next(filter(None, (_matches(checks, student=student, problem=n) for n in names)), []) \
                if checks else []
            for f in found:
                pages[student][p]["checks"] += [(reader(f), i) for i in range(len(reader(f).pages))]
            matches = _matches(code, student=student, problem=p) if code else []
            if code and not matches:
                warnings.append(f"{student}: no notebook PDF matches {_fill(code, student=student, problem=p)}")
            for f in matches:
                pages[student][p]["code"] += [(reader(f), i) for i in range(len(reader(f).pages))]
            matches = _matches(combined, student=student, problem=p) if combined else []
            if combined and not matches:
                warnings.append(f"{student}: no combined PDF matches {_fill(combined, student=student, problem=p)}")
            found = []
            for f in matches:
                found += _parts(reader(f), len(pages[student][p]["work"]))
                pages[student][p]["work"] += [(reader(f), i) for i in range(len(reader(f).pages))]
            if matches and not found:
                found = [("Work", 0, len(pages[student][p]["work"]))]
            parts[student, p] = found

    sources = [s for s, pattern in (("paper", paper), ("code", code), ("work", combined)) if pattern]
    everyone = students
    index = {"generated-by": BUILT_BY, "title_pages": title_pages, "paper": paper_files, "packets": []}
    written = []
    for p in problems:
        students, named = everyone, {}
        if has is not None:
            students = [s for s in everyone if (s, p) in has]
            named = {s: has[s, p][1] for s in students}
            if by_version:
                students.sort(key=lambda s: has[s, p][0])
            if not students:
                warnings.append(f"{p}: none of the copies has it, so it has no packet")
                continue
        if combined:
            layout = _contents_layout(len(students), [(max((len(parts.get((s, q), ())) for q in problems), default=1)
                                                       or 1) + bool(checks) for s in students])
        else:
            layout = _contents_layout(len(students), len(sources) + bool(checks))
        contents_pages = layout[1]
        # page numbers for the contents, counting the contents pages
        sections, entries, start = [], [], contents_pages
        for student in students:
            subsections, cursor = [], start
            notes = len(pages[student][p]["checks"])
            if checks:
                subsections.append(("Checks", cursor, notes))
                cursor += notes
            if combined:
                subsections += [(t, cursor + first, n) for t, first, n in parts[student, p]] or [("Work", cursor, 0)]
                cursor += len(pages[student][p]["work"])
            for source in ([] if combined else sources):
                count = len(pages[student][p][source])
                title = "Paper (whole scan)" if source == "paper" and student in whole_scan else source.title()
                subsections.append((title, cursor, count))
                cursor += count
            count = notes + max(cursor - start - notes, 1)  # 1: a page saying nothing was submitted
            title = f"{student} ({named[student]})" if named.get(student) else student
            sections.append(_Section(title, start, subsections))
            entries.append({"student": student, "first_page": start, "pages": count, "checks_pages": notes})
            start += count

        writer = pypdf.PdfWriter()
        n = len(students)
        links = _add_contents(writer, layout, f"{p} grading packet",
                              f"{n} student{'s' if n != 1 else ''} · {start} pages", sections)
        for student in students:
            label = f"{student} — {p}" + (f" — {named[student]}" if named.get(student) else "")
            for src, i in pages[student][p]["checks"]:
                stamp_page(writer.add_page(src.pages[i]), f"{label} — Checks, for the grader")
            student_pages = [page for source in sources for page in pages[student][p][source]]
            for src, i in student_pages:
                stamp_page(writer.add_page(src.pages[i]), label)
            if not student_pages:
                stamp_page(writer.add_blank_page(*_LETTER), f"{label}: nothing submitted for this problem")
        for page, rect, target in links:
            writer.add_annotation(page_number=page, annotation=Link(rect=rect, target_page_index=target))
        writer.add_outline_item(title="Contents", page_number=0)
        for section in sections:
            parent = writer.add_outline_item(title=section.title, page_number=section.first)
            for title, first, count in section.subsections:
                if count:
                    writer.add_outline_item(title=title, page_number=first, parent=parent)

        name = f"{p}-Grading.pdf"
        with open(output_dir / name, "wb") as f:
            writer.write(f)
        written.append(output_dir / name)
        index["packets"].append({"problem": p, "file": name, "pages": len(writer.pages),
                                 "contents_pages": contents_pages, "students": entries})
    (output_dir / PACKET_INDEX).write_text(json.dumps(index, indent=2), encoding="utf-8")
    return PacketResult(written, warnings)


def _pages_by_label(files, reader, hand, problems) -> dict:
    """Each problem's pages of a copy's sorted scan, by their labels
    (``P1 (a)``); one without a problem's label goes with the page before
    it"""
    import re

    numbers = {c.number: p for p in problems for c in [hand.choice(p)] if c is not None}
    found = {p: [] for p in numbers.values()}
    for path in files:
        current = None
        source = reader(path)
        labels = list(source.page_labels)
        for i in range(len(source.pages)):
            match = re.match(r"^P(\d+) ", labels[i] if i < len(labels) else "")
            if match:
                current = numbers.get(int(match.group(1)))
            if current is not None:
                found[current].append((source, i))
    return found


def _dealt_choices(dealt, students, problems):
    """``{(copy, problem): (order, text)}`` for the problems each copy was
    dealt: where its version comes in a packet, and how the packet names it
    (``version B``, ``HT-0142 version B``); ``None`` without `dealt`

    :raises ValueError: for a student who isn't a copy, or a problem no
        copy was dealt
    """
    from ..assignments._dealt import as_dealt

    dealt = as_dealt(dealt)
    if dealt is None:
        return None
    unknown = [s for s in students if s not in dealt.hands]
    if unknown:
        raise ValueError(f"{', '.join(unknown[:5])}{' ...' if len(unknown) > 5 else ''}: not a copy in "
                         f"{dealt.map.name}: with dealt=, students are copy numbers")
    order = {c: k for k, c in enumerate(dealt.choices)}
    found = {}
    for s in students:
        for p in problems:
            choice = dealt.hand(s).choice(p)
            if choice is not None:
                found[s, p] = (order[choice], dealt.text(choice))
    missing = [p for p in problems if not any(h.choice(p) for h in dealt.hands.values())]
    if missing:
        raise ValueError(f"{', '.join(missing)}: no copy in {dealt.map.name} has it: give the problems' names, IDs or "
                         f"numbers ({', '.join(sorted({c.id or c.name for c in dealt.choices}))})")
    return found


def combine_handwork(students: list[str] | None, problems: list[str], notebook: str, handwork: str | None,
                     output: str | Path, engine: str | None = None, copies: str | Path | dict[str, str] | None = None,
                     dealt: str | Path | Dealt | None = None, jobs: int | None = None) -> PacketResult:
    """Export each student's notebook for each problem with their hand
    work (``export_pdf(handwork=...)``), ready for
    :func:`build_grading_packets` ``(combined=...)``

    The hand work is the scan (or annotated PDF) of their worksheet; each
    problem's notebook takes its own pages, by the page map its student
    version carries.

    For numbered copies graded without names (D122), give `copies`: then
    ``{student}`` is the copy number and ``{name}`` the student's name,
    for finding their notebook, and the notebook is exported with the
    name replaced by ``Copy <number>``. The copy number the student typed
    into it (``Copy = 48217``) is checked against the cover's, and a
    notebook not found by name is found by it
    (:func:`kilojoule.rubric.anonymized_notebook`), so the combined PDF
    doesn't name them. Its hand work is the copy's sorted scan
    (``"Sorted/{student}.pdf"``), which has no cover.

    :param students: student names (with `copies`: the copy numbers to
        combine, default all of them)
    :param problems: problem names, for ``{problem}``
    :param notebook: pattern for a student's notebook for a problem, e.g.
        ``"Submissions/{student}/{problem}.ipynb"``
    :param handwork: pattern for a student's hand work, e.g.
        ``"Paper_Submissions/{student}*.pdf"`` (``{problem}`` may be used
        too, for hand work handed in by problem), or ``None`` when there
        isn't any
    :param output: pattern for the combined PDF, e.g.
        ``"Combined/{student}-{problem}.pdf"``
    :param engine: the LaTeX engine (default: as ``export_pdf``)
    :param copies: the covers list (``covers.csv`` with the names typed
        in) or ``{copy: name}``, for numbered copies
    :param dealt: for copies with different versions or problems (roadmap
        D134): the assignment file, or its page map. Only the problems a
        copy was dealt are looked for, and a notebook that isn't its
        version's is reported
    :param jobs: how many to export at once (default: one for every two
        of the computer's processors, up to 6). With 1 they're exported
        in this process
    :returns: a :class:`PacketResult`
    """
    from ._exporting import export_all

    items, problems_found = plan_exports(students, problems, notebook, handwork, output, engine, copies, dealt)
    said, written = {}, []
    for event, i, warnings, ok in export_all(items, jobs):
        if event == "done":
            said[i] = warnings
            written += [i] if ok else []
    # in the order of the students, whichever was finished first
    problems_found += [w for i in sorted(said) for w in said[i]]
    return PacketResult([items[i].output for i in sorted(written)], problems_found)


def plan_exports(students: list[str] | None, problems: list[str], notebook: str, handwork: str | None,
                 output: str | Path, engine: str | None = None, copies: str | Path | dict[str, str] | None = None,
                 dealt: str | Path | Dealt | None = None) -> tuple:
    """What :func:`combine_handwork` exports: ``(exports, warnings)``,
    each a :class:`~kilojoule.rubric._exporting.Export`. The notebooks
    are all found before any is exported, which writes files beside them"""
    from ..assignments._dealt import as_dealt
    from ._anonymous import _copies
    from ._exporting import Export

    names = _copies(copies) if copies is not None else {}
    if copies is not None and students is None:
        students = list(names)
    items, problems_found = [], []
    students, problems = [str(s) for s in students], [str(p) for p in problems]
    has = _dealt_choices(dealt, students, problems)
    given = as_dealt(dealt)
    for student in students:
        fields = {"student": student, "name": names.get(student, student)}
        if copies is not None and student not in names:
            problems_found.append(f"{student}: not in the covers list")
            continue
        for problem in problems:
            if has is not None and (student, problem) not in has:
                continue
            notebooks = _matches(notebook, problem=problem, **fields)
            scans = _matches(handwork, problem=problem, **fields) if handwork else []
            if copies is not None:
                notebooks = _check_copy_typed(notebooks, notebook, problem, student, problems_found)
            if not notebooks:
                problems_found.append(f"{student}, {problem}: no notebook matches "
                                      f"{_fill(notebook, problem=problem, **fields)}")
                continue
            if given is not None:
                problems_found += _wrong_version(notebooks[0], given.hand(student).choice(problem), student, problem)
            if handwork and len(scans) != 1:
                problems_found.append(
                    f"{student}, {problem}: {len(scans)} hand-work PDFs match "
                    f"{_fill(handwork, student=student, problem=problem)}, so the notebook is exported without "
                    "hand work")
            items.append(Export(f"{student}, {problem}", notebooks[0],
                                Path(_fill(output, student=student, problem=problem)),
                                scans[0] if len(scans) == 1 else None, engine,
                                (student, names[student], problem) if copies is not None else None))
    return items, problems_found


def _notebook_version(notebook) -> str:
    """The version a student notebook was made for, from its worksheet
    metadata (``""`` if it doesn't say)"""
    try:
        data = json.loads(Path(notebook).read_text(encoding="utf-8"))
        return str(data.get("metadata", {}).get("kilojoule", {}).get("worksheet", {}).get("version") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def _wrong_version(notebook, choice, student, problem) -> list:
    """A line if a student's notebook was made for another version than
    their copy's"""
    used = _notebook_version(notebook)
    if not used or not choice.varied or used == choice.version:
        return []
    return [f"{student}, {problem}: {Path(notebook).name} is version {used}'s notebook, but the copy is version "
            f"{choice.version}: its numbers are the other version's"]


def _check_copy_typed(notebooks, pattern, problem, number, problems_found) -> list:
    """The notebook of copy `number`: the one found by name, checked
    against the copy number typed into it, else the one the pattern finds
    with any name whose typed number is `number`"""
    from ._anonymous import notebook_copy

    def typed(path):
        try:
            return notebook_copy(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None

    if notebooks:
        found = typed(notebooks[0])
        if found is None:
            problems_found.append(f"{number}, {problem}: {notebooks[0].name} has no copy number typed in "
                                  "(Copy = ...)")
        elif found != number:
            problems_found.append(f"{number}, {problem}: {notebooks[0].name} says it's copy {found}, but the "
                                  f"cover with that name is copy {number}: check them")
        return notebooks
    others = sorted(Path(p) for p in glob.glob(_fill(pattern, problem=glob.escape(problem), name="*",
                                                      student=glob.escape(number))))
    by_number = [p for p in others if not _working_file(p) and typed(p) == number]
    if len(by_number) == 1:
        problems_found.append(f"{number}, {problem}: found {by_number[0].name} by the copy number typed in it, "
                              "not by the name on the cover")
        return by_number
    if len(by_number) > 1:
        problems_found.append(f"{number}, {problem}: {len(by_number)} notebooks say they're copy {number}: "
                              + ", ".join(p.name for p in by_number))
    return []


def _anonymous_copy(path: Path, number: str, name: str, problem: str) -> tuple:
    """A copy of a student's notebook with their name replaced by the
    copy number, written beside it (so its figures' relative paths still
    work) under a name without theirs, for export

    :returns: ``(path, warnings)``
    """
    from ._anonymous import anonymized_notebook

    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    clean, left = anonymized_notebook(nb, number, name)
    out = Path(path).with_name(f".kj-copy-{number}-{problem}.ipynb")
    out.write_text(json.dumps(clean), encoding="utf-8")
    return out, left


def _marked_copy(packet, marked_dir):
    """The marked copy of `packet` in `marked_dir`: the file of the same
    name, or the one file whose name starts with it (``P1-Grading_annotated.pdf``)"""
    stem = Path(packet).stem
    candidates = sorted(p for p in marked_dir.glob(glob.escape(stem) + "*.pdf"))
    others = [p for p in candidates if p.resolve() != Path(packet).resolve()]
    if len(others) > 1:
        names = ", ".join(p.name for p in others)
        raise FileExistsError(f"{marked_dir} has more than one marked copy of {Path(packet).name}: {names}. Keep one.")
    if others:
        return others[0]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No marked copy of {Path(packet).name} in {marked_dir}. Export it from the tablet "
        "with its markings into that folder."
    )


def split_grading_packets(packets_dir: str | Path, output: str | Path, marked_dir: str | Path | None = None,
                          prepend: str | Path | None = None, append: str | Path | None = None) -> PacketResult:
    """Split marked grading packets back into one PDF per student

    Each student's PDF holds `prepend` (e.g. their scored rubric), their
    exam's title pages, their pages from every problem's packet in order,
    then `append`. Markings made on the pages come along with them.

    :param packets_dir: the folder :func:`build_grading_packets` wrote to
    :param output: where to write each student's PDF, with ``{student}`` in
        it, e.g. ``"Return/{student}-Final Exam.pdf"``
    :param marked_dir: folder holding the marked packets, each named like its
        packet or starting with its name (Default value = None, `packets_dir`)
    :param prepend: pattern for PDFs to put first, e.g.
        ``"Rubrics_Graded/{student}-Rubric.pdf"`` (Default value = None)
    :param append: pattern for PDFs to put last (Default value = None)
    :returns: a :class:`PacketResult`
    :raises ValueError: if a marked packet has a different number of pages
        than when it was built, so its pages can't be matched to students
    """
    pypdf = _pypdf()
    if "{student}" not in str(output):
        raise ValueError("output needs {student} in it, so each student gets their own PDF")
    packets_dir = Path(packets_dir)
    marked_dir = Path(marked_dir) if marked_dir else packets_dir
    index_path = packets_dir / PACKET_INDEX
    if not index_path.exists():
        raise FileNotFoundError(f"No {PACKET_INDEX} in {packets_dir}: build the packets with build_grading_packets")
    index = json.loads(index_path.read_text(encoding="utf-8"))

    marked = []
    for packet in index["packets"]:
        path = _marked_copy(packets_dir / packet["file"], marked_dir)
        reader = pypdf.PdfReader(str(path))
        if len(reader.pages) != packet["pages"]:
            raise ValueError(
                f"{path.name} has {len(reader.pages)} pages, but {packet['file']} was built with "
                f"{packet['pages']}. Pages were added or removed while marking, so they can't be "
                "matched to students."
            )
        marked.append((packet, reader))

    warnings, written = [], []
    title_pages = index.get("title_pages", 0)
    # every packet's: a problem some copies don't have (D134) lists only those that do
    students = list(dict.fromkeys(entry["student"] for packet in index["packets"] for entry in packet["students"]))
    for student in students:
        writer = pypdf.PdfWriter()
        if prepend:
            files = _matches(prepend, student=student)
            if not files:
                warnings.append(f"{student}: nothing matches {_fill(prepend, student=student)}")
            for f in files:
                writer.append(str(f), import_outline=False)
        if title_pages:
            remaining = title_pages
            for f in index.get("paper", {}).get(student, []):
                if remaining <= 0:
                    break
                if not Path(f).exists():
                    warnings.append(f"{student}: title pages not added; {f} is gone")
                    break
                count = min(remaining, len(pypdf.PdfReader(f).pages))
                writer.append(f, pages=(0, count), import_outline=False)
                remaining -= count
        for packet, reader in marked:
            entry = next((e for e in packet["students"] if e["student"] == student), None)
            if entry is None:
                continue
            first, notes = entry["first_page"], entry.get("checks_pages", 0)  # the grader's, not theirs
            writer.append(reader, pages=(first + notes, first + entry["pages"]), import_outline=False)
        if append:
            for f in _matches(append, student=student):
                writer.append(str(f), import_outline=False)
        path = Path(_fill(output, student=student))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            writer.write(f)
        written.append(path)
    return PacketResult(written, warnings)
