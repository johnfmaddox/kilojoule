"""Problem banks

A problem bank is a folder of problems, each a problem folder in the
layout (``<name>.ipynb`` the source at its top), registered by the
``problem.toml`` beside it. The problem's ID is its bank's prefix
and a number, ``HT-0142``, independent of course and term, so a
problem can serve several courses and keep its ID when its title or
folder changes::

    import kilojoule as kj
    kj.problems.search("cylinder", geometry="circular cylinder", kind="exam")
    kj.problems.get("HT-0142").folder
    kj.problems.browse()          # the same with widgets, in a notebook

    kilojoule problems search cylinder --where geometry="circular cylinder"
    kilojoule problems new "Banks/heat-transfer/External/Cylinder in Crossflow"

A bank's ``bank.toml`` gives its prefix and the facets its problems may
use::

    schema = 1
    prefix = "HT"
    title = "Heat transfer"
    last = 142          # the highest number given, kept by `new`

    [applies_to]
    geometry = ["circular cylinder", "flat plate", "tube bank"]

and each problem's ``problem.toml`` its ID, title, what it suits, its
facets and more::

    schema = 1
    id = "HT-0142"
    title = "Cylinder in Crossflow"
    description = "Drag and heat loss of a pipe in an airstream"
    kind = ["example", "exam"]
    topics = ["external convection", "drag"]
    minutes = 20
    derived_from = "HT-0140"      # a variant of another problem
    formulas = ["heat_transfer.churchill_bernstein"]   # written by the build

    authors = ["Jane Doe"]        # who wrote it, its copyright and license:
    copyright = "2026 Jane Doe"   # the bank's when it gives none
    license = "CC-BY-4.0"

    [provenance]                  # where it came from
    origin = "adapted"
    source = "Bergman et al. (2011), Example 7.4"

    [applies_to]
    geometry = "circular cylinder"

    [[used]]                      # each time it was used or handed out
    course = "ME321"
    term = "Spring 2023"
    assignment = "Exam 1"
    kind = "exam"

Banks are found where formula sets are: built in, in installed
packages, in the user's config folder, in ``problems/`` beside a course's
``kilojoule.toml``, and wherever a ``kilojoule.toml`` lists them::

    [problems]
    banks = ["~/Banks/heat-transfer", "~/Banks/thermodynamics"]

A problem's **versions** vary its givens: a ``vary=`` marker on
a given's line, or ``[vary]`` in its ``problem.toml``, and
``build FOLDER --version B`` builds one; see :mod:`kilojoule.problems._vary`::

    D = Quantity(25, 'mm')          #[vary=20..40 step=5]

    kilojoule problems check HT-0142 --versions 30

See :mod:`kilojoule.problems._bank` for the details.
"""

from __future__ import annotations

from ._bank import (
    BANK_FILE,
    KINDS,
    ORIGINS,
    PROBLEM_FILE,
    USE_KINDS,
    Bank,
    Library,
    NewProblem,
    Problem,
    ProblemFileWarning,
    ProblemList,
    Provenance,
    Term,
    Use,
    formulas_used,
    new_problem,
    refresh_formulas,
    roots,
)
from ._bank import record_use as _record_use
from ._vary import (CheckReport, Version, VaryError, check_versions, make_salt, make_version, make_versions,
                    read_plan)
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["get", "search", "browse", "all", "banks", "variants", "reload", "validate", "new_problem",
           "refresh_formulas", "formulas_used", "roots", "record_use", "Problem", "Bank", "ProblemList",
           "ProblemFileWarning",
           "NewProblem", "Provenance", "Use", "Term", "BANK_FILE", "PROBLEM_FILE", "KINDS", "USE_KINDS", "ORIGINS",
           "make_version", "make_versions", "check_versions", "read_plan", "make_salt", "Version", "CheckReport", "VaryError"]

_library = Library()


def get(pid: str) -> Problem:
    """A problem, by its ID::

        problem = kj.problems.get("HT-0142")
        problem.title       # 'Cylinder in Crossflow'
        problem.notebook    # its source notebook, in its folder in the bank
        kj.problems.get("ht-142") is problem    # True: capitals and leading zeros don't matter

    :param pid: the problem's ID, such as ``"HT-0142"``
    :returns: the problem
    :raises KeyError: if no bank has it
    """
    return _library.get(pid)


def all() -> ProblemList:  # noqa: A001 - kj.problems.all() reads well
    """Every problem in every bank, in the order of their IDs::

        kj.problems.all()                       # a table: each problem's ID, title, kind and minutes
        kj.problems.all().ids()                 # ['HT-0140', 'HT-0142', 'HT-0150', 'HT-0163'], for a bank of four
        kj.problems.all().where(kind="exam")    # only the ones that suit an exam

    :returns: the problems, shown as a table
    """
    return ProblemList(sorted(_library.problems().values(), key=lambda p: p.id))


def search(text: str = "", **conditions: Any) -> ProblemList:
    """Find problems by words::

        kj.problems.search("cylinder", kind="exam", geometry="circular cylinder")

    A problem matches when its ID, title, description, topics, kind,
    facets or formulas have every word.

    :param text: the words to look for (default: every problem)
    :param **conditions: what the problems must fit, as
        :meth:`ProblemList.where` takes them: ``kind="exam"``,
        ``geometry="circular cylinder"``
    :returns: the problems found, shown as a table
    """
    found = all().search(text)
    return found.where(**conditions) if conditions else found


def browse(text: str = "", unused: str = "", **conditions: Any) -> Any:
    """Search the problems with boxes and lists, in a notebook::

        kj.problems.browse("cylinder", kind="exam", unused="fa25")

    There's a box for words, a list for each thing that narrows the
    search, and a "not used since" term. Each problem shows its statement,
    and the problems you add are written as the ``problems:`` lines of an
    assignment's file.

    It needs ipywidgets (``pip install "kilojoule[widgets]"``). Without
    it, it gives the table :func:`search` gives.

    :param text: words to start the search with
    :param unused: a term, such as ``"fa25"``, to start with only the
        problems not used in it or since
    :param **conditions: what the problems must fit, as
        :meth:`ProblemList.where` takes them: ``kind="exam"``,
        ``geometry="circular cylinder"``
    :returns: the browser, which a cell that ends with it shows
    """
    from ._browse import browse as _browse

    return _browse(text, unused=unused, **conditions)


def banks() -> dict[str, Bank]:
    """Every problem bank there is::

        banks = kj.problems.banks()
        list(banks)          # ['HT'], with one bank
        banks["HT"].title    # 'Heat transfer'
        banks["HT"].path     # the bank's folder

    :returns: the banks, by the prefix of their problems' IDs
    """
    return dict(_library.banks())


def variants(pid: str) -> ProblemList:
    """The problems derived from problem `pid`"""
    return ProblemList(_library.variants(_library.get(pid).id))


def reload(start: str | Path | None = None) -> None:
    """Read every bank again (after adding or editing a problem, or
    changing the working folder; `start` is the folder ``kilojoule.toml``
    is looked for from)"""
    _library.reload(start)


def record_use(problem: str | Path, course: str, term: str, assignment: str = "", kind: str = "", version: str = "",
               date: str | None = None, solutions: bool = False, public: bool = False, instructor: str = "",
               note: str = "") -> Use | None:
    """Record in a problem's ``problem.toml`` that it was used: a
    ``[[used]]`` table::

        kj.problems.record_use("HT-0142", "ME321", "sp23", "Exam 1", kind="exam")

    :param problem: its ID, a :class:`Problem` or its folder
    :param term: ``sp23``, ``Su26``, ``Spring 2023`` ...
    :param solutions: its solution was handed out too
    :param public: it was posted publicly, not only to the class
    :returns: the use, or ``None`` if the file has it already
    """
    from pathlib import Path

    if isinstance(problem, Problem):
        file = problem.file
    elif Path(str(problem)).is_dir():
        from ..assignments._problem import find_problem

        file = find_problem(problem).folder / PROBLEM_FILE
    else:
        file = _library.get(str(problem)).file
    use = _record_use(file, course, term, assignment, kind, version, date, solutions, public, instructor, note)
    _library.forget()
    return use


def validate(start: str | Path | None = None, strict: bool = False) -> list:
    """Every problem in the banks' files, as ``(path, message)``: files
    that can't be read, IDs missing or given twice, facets the bank
    doesn't list, uses whose term can't be read, problem folders with
    no ``problem.toml``; with `strict`, problems that don't give their
    authors, license or provenance, and adapted or copied problems that
    were posted publicly"""
    _library.reload(start, warn=False)
    return _library.issues(strict)
