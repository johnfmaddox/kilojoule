"""Grading numbered copies without names (roadmap feature 20, step 10, D122)

A numbered exam's copies are graded by number: the packets, the score
sheet and the rubrics use the copy numbers where they'd use names (pass
the numbers as ``students``), and the covers, where students wrote their
names, are kept out of the packets (:func:`kilojoule.assignments.sort_scans`
puts them in ``covers.pdf``). After grading, :func:`link_scores` joins the
numbers to the names, from ``covers.csv`` with the names typed in::

    from kilojoule.rubric import read_covers, link_scores
    copies = read_covers("Sorted/covers.csv")       # {"11254": "Doe, Jane", ...}
    ...                                              # grade by number
    link_scores(copies, totals="Totals.csv", output="Totals-Names.csv",
                files={"Return/{student}.pdf": "Return_Named/{name}.pdf"},
                covers_pdf="Sorted/covers.pdf")

A notebook names its student (its ``Name = '...'`` cell and what that
shows), so :func:`kilojoule.rubric.combine_handwork` with ``copies=``
exports a copy of it with the name replaced by the copy number. A
numbered exam's student version asks for the copy number too
(``Copy = 48217``): it's checked against the cover's, and finds the
notebook when the name doesn't.
"""

from __future__ import annotations

import copy as _copy
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from collections.abc import Callable

#: what a name is replaced with in a notebook graded by number
COPY_LABEL = "Copy {copy}"

_NAME_RE = re.compile(r"""^\s*Name\s*=\s*(?P<q>['"])(?P<name>.*?)(?P=q)""", re.M)
_COPY_RE = re.compile(r"""^\s*Copy\s*=\s*(?P<q>['"]?)\s*(?P<copy>\d+)\s*(?P=q)""", re.M)


@dataclass
class LinkResult:
    """What :func:`link_scores` did"""

    written: List[Path] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def report(self) -> str:
        lines = [f"wrote {len(self.written)} files"] + [f"  {p}" for p in self.written]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def read_covers(path: str | Path, require_names: bool = True) -> Dict[str, str]:
    """The copy numbers and names in a covers list (``covers.csv``, from
    :func:`kilojoule.assignments.sort_scans`, with the names typed in from
    the covers; or a roster's ``<name>-Copies.csv``)

    :param require_names: refuse a copy with no name typed in (default);
        ``False`` keeps it, with ``""`` for its name (for grading, before
        the names are typed in)
    :returns: ``{copy: name}``, in the list's order
    :raises ValueError: a number that isn't a copy number, a copy listed
        twice, a name given to two copies, or (with `require_names`) a
        copy with no name; the message lists every one
    """
    from ..assignments._copies import valid_copy_number

    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    errors, copies, seen = [], {}, {}
    for n, row in enumerate(rows, start=2):
        number, name = (row.get("copy") or "").strip(), _typed_name(row)
        if not number and not name:
            continue
        if not valid_copy_number(number):
            errors.append(f"line {n}: {number!r} isn't a copy number (five digits with a check digit)")
        elif number in copies:
            errors.append(f"line {n}: copy {number} is listed twice")
        elif not name:
            if require_names:
                errors.append(f"line {n}: copy {number} has no name")
            else:
                copies[number] = ""
        elif name.casefold() in seen:
            errors.append(f"line {n}: {name} has copy {seen[name.casefold()]} already")
        else:
            copies[number] = name
            seen[name.casefold()] = number
    if errors:
        raise ValueError(f"{path.name} has entries to fix:\n  - " + "\n  - ".join(errors))
    return copies


def _typed_name(row: dict) -> str:
    """A covers list row's name, also when it was typed without the quotes
    a comma needs (``48217,Doe, Jane``)"""
    more = row.get(None) or [] if list(row)[:2] == ["copy", "name"] else []
    return ",".join([row.get("name") or "", *more]).strip().rstrip(",").rstrip()


def _copies(copies) -> Dict[str, str]:
    """`copies` as ``{copy: name}``: a covers list's path, or the dict"""
    return read_covers(copies) if isinstance(copies, (str, Path)) else dict(copies)


# ------------------------------------------------------------- notebooks


def _variants(name: str) -> List[str]:
    """Ways a name may be written: as given, and ``First Last`` for
    ``Last, First``"""
    out = [name]
    if "," in name:
        last, first = [p.strip() for p in name.split(",", 1)]
        out += [f"{first} {last}"]
    return [v for v in out if v]


def notebook_names(nb: dict) -> List[str]:
    """The names a notebook's ``Name = '...'`` cells give (other than the
    ``Jane Doe`` placeholder)"""
    found = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        for match in _NAME_RE.finditer(source):
            name = match.group("name").strip()
            if name and name != "Jane Doe" and name not in found:
                found.append(name)
    return found


def notebook_copy(nb: dict) -> Optional[str]:
    """The copy number a student typed into their notebook
    (``Copy = 48217``), or ``None`` (none, or left at 0)"""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        match = _COPY_RE.search("".join(cell.get("source", [])))
        if match and match.group("copy").strip("0"):
            return match.group("copy")
    return None


def name_replacer(names: list[str], number: str) -> Callable:
    """A function giving a text with each of `names` (also as ``First
    Last``) replaced by ``Copy <number>``"""
    variants = sorted({v for n in names for v in _variants(n)}, key=len, reverse=True)
    if not variants:
        return lambda text: text
    pattern = re.compile("|".join(re.escape(v) for v in variants), re.I)
    label = COPY_LABEL.format(copy=number)
    return lambda text: pattern.sub(label, text)


def anonymized_notebook(nb: dict, number: str, name: Optional[str] = None) -> tuple:
    """A copy of a notebook with its student's name replaced by
    ``Copy <number>``, in every cell's source and output

    The names replaced are those its ``Name = '...'`` cells give, and
    `name` (the name on the cover), each also as ``First Last``.

    :returns: ``(notebook, warnings)``: a warning for each cell where a
        part of a name (a word of three letters or more) is still found
    """
    names = notebook_names(nb) + ([name] if name else [])
    replace = name_replacer(names, number)

    def clean(value):
        if isinstance(value, str):
            return replace(value)
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        return value

    out = _copy.deepcopy(nb)
    for cell in out.get("cells", []):
        cell["source"] = clean(cell.get("source", []))
        for output in cell.get("outputs", []) or []:
            if "text" in output:
                output["text"] = clean(output["text"])
            if "data" in output:
                output["data"] = {k: (v if k.startswith("image/") else clean(v)) for k, v in output["data"].items()}
    words = {w for n in names for w in re.findall(r"[^\W\d_]{3,}", n)}
    warnings = []
    if words:
        left = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(words)) + r")\b", re.I)
        for i, cell in enumerate(out.get("cells", []), start=1):
            text = "".join(cell.get("source", []))
            for output in cell.get("outputs", []) or []:
                text += str(output.get("text", "")) + str({k: v for k, v in output.get("data", {}).items()
                                                          if not k.startswith("image/")})
            found = sorted({m.group(1) for m in left.finditer(text)})
            if found:
                warnings.append(f"cell {i} still has {', '.join(found)}")
    return out, warnings


# ------------------------------------------------------------- linking


def _fill(pattern, **fields) -> str:
    text = str(pattern)
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text


def link_scores(copies: str | Path, totals: str | Path | None = None, output: str | Path | None = None,
                files: dict[str | Path, str | Path] | None = None, covers_pdf: str | Path | None = None) -> LinkResult:
    """Join copy numbers back to names after grading

    :param copies: the covers list (``covers.csv`` with names typed in),
        or ``{copy: name}``
    :param totals: the totals ``.csv`` :func:`kilojoule.rubric.fill_rubrics`
        wrote, by copy number
    :param output: where to write the totals by name: a ``.csv`` with a
        ``name`` column first, then ``copy``, the problems and the total,
        sorted by name
    :param files: ``{from: to}`` patterns: each copy's file ``from``
        (with ``{student}`` for its number) is copied to ``to`` (with
        ``{name}``, and ``{copy}`` if wanted), e.g.
        ``{"Return/{student}.pdf": "Return_Named/{name}.pdf"}``
    :param covers_pdf: the covers' PDF (``covers.pdf``): each copy's cover,
        with the name the student wrote, goes first in its PDFs linked by
        `files`
    :returns: a :class:`LinkResult`
    """
    import shutil

    copies = _copies(copies)
    result = LinkResult()
    if totals is not None:
        if output is None:
            raise ValueError("give output=, the .csv to write the totals by name to")
        with open(totals, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        header, body = rows[0], rows[1:]
        possible = [r for r in body if r and r[0] == "possible"]
        graded = {r[0]: r[1:] for r in body if r and r[0] != "possible"}
        named = sorted(((copies[c], c, cells) for c, cells in graded.items() if c in copies),
                       key=lambda t: t[0].casefold())
        for c in graded:
            if c not in copies:
                result.warnings.append(f"copy {c} has scores but no name in the covers list")
        for c, name in copies.items():
            if c not in graded:
                result.warnings.append(f"{name} (copy {c}) has no scores in {Path(totals).name}")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "copy", *header[1:]])
            for r in possible:
                writer.writerow(["possible", "", *r[1:]])
            for name, c, cells in named:
                writer.writerow([name, c, *cells])
        result.written.append(output)
    covers = _cover_pages(covers_pdf) if covers_pdf else {}
    for source, target in (files or {}).items():
        if "{name}" not in str(target):
            raise ValueError(f"{target} needs {{name}} in it, so each student gets their own file")
        for c, name in copies.items():
            src = Path(_fill(source, student=c))
            if not src.exists():
                result.warnings.append(f"{name} (copy {c}): no {src}")
                continue
            dst = Path(_fill(target, name=name, copy=c))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix.lower() == ".pdf" and covers_pdf:
                if c in covers:
                    _with_cover(src, dst, covers_pdf, covers[c])
                else:
                    shutil.copyfile(src, dst)
                    result.warnings.append(f"{name} (copy {c}): no cover in {Path(covers_pdf).name}")
            else:
                shutil.copyfile(src, dst)
            result.written.append(dst)
    return result


def _cover_pages(path) -> Dict[str, int]:
    """Each copy's page in the covers' PDF, by its page label (the copy
    number, as sort_scans labels it)"""
    import pypdf

    reader = pypdf.PdfReader(str(path))
    try:
        labels = list(reader.page_labels)
    except Exception:
        return {}
    pages: Dict[str, int] = {}
    for i, label in enumerate(labels):
        pages.setdefault(label, i)
    return pages


def _with_cover(src: Path, dst: Path, covers_pdf, page: int) -> None:
    import pypdf

    writer = pypdf.PdfWriter()
    writer.append(str(covers_pdf), pages=(page, page + 1), import_outline=False)
    writer.append(str(src), import_outline=False)
    with open(dst, "wb") as f:
        writer.write(f)
