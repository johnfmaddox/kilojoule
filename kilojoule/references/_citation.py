"""
    _citation
    ~~~~~~~~~
    How to cite kiloJoule itself, from ``CITATION.cff`` (Citation File
    Format), the file GitHub's "Cite this repository" button and Zenodo
    read. It lives at the repository's root; the build copies it into the
    package (setup.py), so it's found in both places::

        from kilojoule import _citation
        _citation.reference()      # a kilojoule.references.Reference
        _citation.metadata()       # the file's fields, as a dict

    ``kj.Sources()`` lists kiloJoule with this reference (feature 19).
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from . import Reference

logger = logging.getLogger(__name__)

__all__ = ["path", "metadata", "reference", "parse"]

#: where kiloJoule is found when CITATION.cff isn't
REPOSITORY = "https://github.com/johnfmaddox/kilojoule"


def path() -> Path:
    """CITATION.cff: the package's copy (an installed wheel), else the
    repository's (a checkout or an editable install), else ``None``"""
    package = Path(__file__).resolve().parent.parent
    for candidate in (package / "CITATION.cff", package.parent / "CITATION.cff"):
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=None)
def metadata() -> dict[str, Any]:
    """CITATION.cff's fields as a dict (empty if it can't be read)"""
    found = path()
    if found is None:
        logger.debug("CITATION.cff wasn't found next to kilojoule")
        return {}
    try:
        return parse(found.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.debug("couldn't read %s", found, exc_info=True)
        return {}


def parse(text: str) -> dict[str, Any]:
    """The fields of a CITATION.cff, as a dict

    Reads the part of YAML such a file uses: ``key: value`` at the top
    level (quoted or not), and lists under a key, of plain values
    (``- thermodynamics``) or of ``key: value`` maps (authors). Comments
    and blank lines are skipped.

    :raises ValueError: for a line it doesn't read
    """
    fields, key, items = {}, None, None
    for number, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()
        if indent == 0:
            name, sep, value = body.partition(":")
            if not sep:
                raise ValueError(f"CITATION.cff line {number}: expected 'key: value'")
            key, value = name.strip(), value.strip()
            if value:
                fields[key], items = _scalar(value), None
            else:
                items = fields[key] = []
            continue
        if items is None:
            raise ValueError(f"CITATION.cff line {number}: indented under a key with a value")
        if body.startswith("- "):
            body = body[2:].strip()
            name, sep, value = body.partition(": ")
            if sep and re.fullmatch(r"[\w-]+", name):
                items.append({name: _scalar(value)})
            else:
                items.append(_scalar(body))
        elif items and isinstance(items[-1], dict):
            name, sep, value = body.partition(":")
            if not sep:
                raise ValueError(f"CITATION.cff line {number}: expected 'key: value'")
            items[-1][name.strip()] = _scalar(value.strip())
        else:
            raise ValueError(f"CITATION.cff line {number}: not a list item")
    return fields


def _strip_comment(line):
    """`line` without a ``#`` comment outside quotes"""
    quote = None
    for i, c in enumerate(line):
        if quote:
            quote = None if c == quote else quote
        elif c in "\"'":
            quote = c
        elif c == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
    return line


def _scalar(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _initials(given):
    """``"John F."`` -> ``"J. F."``"""
    return " ".join(f"{part[0]}." for part in re.split(r"[\s.]+", given) if part)


def reference() -> Reference:
    """kiloJoule as a :class:`~kilojoule.references.Reference`, from
    CITATION.cff: its authors, the year and version of the release it
    names, its license and repository; keyed by the first author's
    surname and that year (``"Maddox2026"``)"""
    from . import Reference

    cff = metadata()
    authors = []
    for person in cff.get("authors") or []:
        if not isinstance(person, dict):
            continue
        if "family-names" in person:
            given = _initials(person.get("given-names", ""))
            authors.append(f"{given} {person['family-names']}".strip())
        elif "name" in person:  # an organization
            authors.append(person["name"])
    year = str(cff.get("date-released", ""))[:4]
    version = cff.get("version", "")
    title = cff.get("title", "kiloJoule")
    surname = authors[0].split()[-1] if authors else "kiloJoule"
    spdx = cff.get("license", "")
    return Reference(
        key=f"{surname}{year}" if year else "kiloJoule",
        authors=tuple(authors),
        year=year,
        title=f"{title}, version {version}" if version else title,
        publication="Python package",
        doi=cff.get("doi", ""),
        url=cff.get("repository-code") or cff.get("url") or REPOSITORY,
        label="" if authors else "kiloJoule",
        access=f"{spdx} License" if spdx else "",
        note=f"released {cff['date-released']}" if cff.get("date-released") else "",
    )
