"""The ``kilojoule`` command: every one of kiloJoule's command lines, under one name

::

    kilojoule course update
    kilojoule homework export "HW1.1a.ipynb"
    kilojoule assignments build "Cylinder in Crossflow"

``kilojoule`` alone lists the commands, and ``kilojoule COMMAND --help``
says what one takes. ``kj`` is the same command for short, as in ``kj
course update``, and so is ``python -m kilojoule ...``, for a Python whose
programs aren't on the path.

Each command belongs to a module, which reads its own arguments
(``kilojoule course ...`` is :func:`kilojoule.course.main`). This file
only says which module answers to which name, so a module can move or be
renamed without its command changing. A command's module can also be run
itself, ``python -m kilojoule.course ...``.
"""

from __future__ import annotations

import difflib
import importlib
import sys
import textwrap
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class Command:
    """One of ``kilojoule``'s commands"""

    name: str
    module: str  #: where its ``main(argv)`` is
    does: str  #: one line, for the list
    steps: Tuple[str, ...] = ()  #: its own commands, for the list


#: The commands, in the order they're listed, under what each group is for
COMMANDS = {
    "Coursework": (
        Command("course", "kilojoule.course",
                "A course's files: get the latest, or build and publish them",
                ("update", "build", "publish", "versions")),
        Command("homework", "kilojoule.homework",
                "Check a homework notebook, and make the files to turn in",
                ("check", "export", "turn-in")),
        Command("settings", "kilojoule.settings",
                "The settings files a notebook reads, and what's wrong with them",
                ("files", "check", "schema")),
    ),
    "Teaching": (
        Command("assignments", "kilojoule.assignments.__main__",
                "Make what students get from solution notebooks; sort scans",
                ("student", "worksheet", "build", "layout", "scan")),
        Command("problems", "kilojoule.problems.__main__",
                "Problem banks: find, number and check problems",
                ("list", "search", "show", "new", "used", "validate", "banks", "check", "salt")),
        Command("questions", "kilojoule.questions.__main__",
                "Conceptual questions: check, hand out and score them",
                ("new", "check", "student", "key", "responses", "score")),
        Command("rubric", "kilojoule.rubric.__main__",
                "Write, combine and render grading rubrics",
                ("export", "render", "combine", "sheet", "fill", "link", "check", "score")),
        Command("grading", "kilojoule.grading.__main__",
                "Grade an assignment from a folder, step by step",
                ("new", "status", "sort", "check", "sheet", "score", "combine", "packets", "fill", "return", "link")),
        Command("walkthrough", "kilojoule.walkthrough.__main__",
                "Make a page that plays a solution, a step at a time"),
    ),
    "Notebooks and formulas": (
        Command("migrate", "kilojoule.migrate",
                "Rewrite notebooks written for an older kiloJoule"),
        Command("formulas", "kilojoule.formulas.__main__",
                "Check formula sets, or write their docs",
                ("validate", "docs")),
    ),
}

_BY_NAME = {command.name: command for group in COMMANDS.values() for command in group}


def usage() -> str:
    """What ``kilojoule --help`` shows: the commands, and each one's own"""
    width = max(map(len, _BY_NAME))
    lines = ["usage: kilojoule COMMAND ...", "",
             "kiloJoule from a terminal. What a command takes: kilojoule COMMAND --help"]
    for group, commands in COMMANDS.items():
        lines += ["", f"{group}:"]
        for command in commands:
            lines.append(f"  {command.name:<{width}}  {command.does}")
            if command.steps:
                indent = " " * (width + 6)
                lines.append(textwrap.fill(", ".join(command.steps), 79, initial_indent=indent,
                                           subsequent_indent=indent))
    lines += ["", "options:",
              "  -h, --help     show this and exit",
              "  -V, --version  show kiloJoule's version and exit",
              "",
              "kj ... and python -m kilojoule ... are the same command."]
    return "\n".join(lines)


def _unknown(name: str) -> str:
    """What to say of a command there isn't: the one meant, if it can be told"""
    owners = [command.name for command in _BY_NAME.values() if name in command.steps]
    if owners:  # a command's own, without the command: kilojoule update
        meant = [f"kilojoule {owner} {name}" for owner in owners]
    else:
        meant = [f"kilojoule {close}" for close in difflib.get_close_matches(name, _BY_NAME, n=1)]
    asking = f" Did you mean {', '.join(meant[:-1])}{' or ' if meant[1:] else ''}{meant[-1]}?" if meant else ""
    return f"kilojoule: there's no command {name!r}.{asking}\nkilojoule --help lists them."


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``kilojoule ARGV``; what it returns is the exit status"""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["help"]:  # kilojoule help, kilojoule help homework
        argv = [*argv[1:], "--help"]
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    if argv[0] in ("-V", "--version"):
        from . import __version__

        print(f"kilojoule {__version__}")
        return 0
    command = _BY_NAME.get(argv[0])
    if command is None:
        print(_unknown(argv[0]), file=sys.stderr)
        return 2
    return importlib.import_module(command.module).main(argv[1:]) or 0
