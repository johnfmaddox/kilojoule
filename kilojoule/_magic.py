"""The names of kiloJoule's cell magic, for everything that reads or writes
a cell's first line (roadmap D223)

``%%kilojoule`` is the name, ``%%kj`` the short form, as ``import kilojoule
as kj``. ``%%showcalc``, the name until 0.7.0, still works and warns; it's
removed in kiloJoule 1.0. Nothing here imports IPython, so the tools that
only read notebooks can use it.
"""

from __future__ import annotations

import re

#: the magic's name: ``%%kilojoule``
NAME = "kilojoule"
#: its short form: ``%%kj``
SHORT = "kj"
#: its name until 0.7.0, deprecated: ``%%showcalc``
OLD = "showcalc"
#: every name a cell can start with
NAMES = (NAME, SHORT, OLD)
#: the line a kiloJoule cell starts with, as kiloJoule writes it
CELL = f"%%{NAME}"

_FIRST = re.compile(r"%%(" + "|".join(NAMES) + r")(?=\s|\Z)")
_LINE = re.compile(r"%(" + "|".join(NAMES) + r")(?=\s|\Z)")


def cell_name(source: str) -> str | None:
    """The name of the magic a cell starts with (``"kilojoule"``, ``"kj"``
    or ``"showcalc"``), whatever blank space is before it; ``None`` if
    it isn't a kiloJoule cell"""
    found = _FIRST.match(source.lstrip())
    return found.group(1) if found else None


def is_cell(source: str) -> bool:
    """Whether a cell's source starts with kiloJoule's cell magic, under
    any of its names"""
    return cell_name(source) is not None


def is_magic_line(line: str) -> bool:
    """Whether `line` is the first line of a kiloJoule cell: the magic and
    its flags"""
    return _FIRST.match(line.strip()) is not None


def body(source: str) -> str:
    """A kiloJoule cell's code, without its magic line; `source` itself if
    it isn't a kiloJoule cell"""
    if not is_cell(source):
        return source
    return source.lstrip().partition("\n")[2]


def renamed(source: str) -> str | None:
    """`source` with the old name of the magic as the new one:
    ``%%showcalc`` as ``%%kilojoule`` on a cell's first line, and
    ``%showcalc`` as ``%kilojoule`` at the start of any line. ``None`` if
    there's nothing to rename"""
    lines = source.split("\n")
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    changed = False
    for i, line in enumerate(lines):
        indent = line[: len(line) - len(line.lstrip())]
        rest = line[len(indent):]
        cell = _FIRST.match(rest) if i == first else None
        if cell and cell.group(1) == OLD:
            lines[i] = f"{indent}%%{NAME}{rest[cell.end():]}"
            changed = True
            continue
        found = _LINE.match(rest)
        if found and found.group(1) == OLD:
            lines[i] = f"{indent}%{NAME}{rest[found.end():]}"
            changed = True
    return "\n".join(lines) if changed else None
