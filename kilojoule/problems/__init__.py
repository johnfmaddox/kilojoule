"""Problem banks (roadmap feature 22)

A problem bank is a folder of problems, each a problem folder in the
D123 layout (``Solution/<name>-Solution.ipynb`` the source), registered
by its ``Solution/problem.toml``. The problem's ID is its bank's prefix
and a number, ``HT-0142`` (D127), independent of course and term, so a
problem can serve several courses and keep its ID when its title or
folder changes::

    import kilojoule as kj
    kj.problems.search("cylinder", geometry="circular cylinder", kind="exam")
    kj.problems.get("HT-0142").folder

    python -m kilojoule.problems search cylinder --where geometry="circular cylinder"
    python -m kilojoule.problems new "Banks/heat-transfer/External/Cylinder in Crossflow"

A bank's ``bank.toml`` gives its prefix and the facets its problems may
use (D128)::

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

    [applies_to]
    geometry = "circular cylinder"

Banks are found where formula sets are (D133): built in, in installed
packages, in the user's config folder, in ``problems/`` beside a course's
``kilojoule.toml``, and wherever a ``kilojoule.toml`` lists them::

    [problems]
    banks = ["~/Banks/heat-transfer", "~/Banks/thermodynamics"]

See :mod:`kilojoule.problems._bank` for the details.
"""

from ._bank import (
    BANK_FILE,
    KINDS,
    PROBLEM_FILE,
    Bank,
    Library,
    NewProblem,
    Problem,
    ProblemFileWarning,
    ProblemList,
    formulas_used,
    new_problem,
    refresh_formulas,
    roots,
)

__all__ = ["get", "search", "all", "banks", "variants", "reload", "validate", "new_problem", "refresh_formulas",
           "formulas_used", "roots", "Problem", "Bank", "ProblemList", "ProblemFileWarning", "NewProblem",
           "BANK_FILE", "PROBLEM_FILE", "KINDS"]

_library = Library()


def get(pid: str) -> Problem:
    """The problem with ID `pid` (``"HT-0142"``)

    :raises KeyError: if no bank has it
    """
    return _library.get(pid)


def all() -> ProblemList:  # noqa: A001 - kj.problems.all() reads well
    """Every problem in every bank found, by ID"""
    return ProblemList(sorted(_library.problems().values(), key=lambda p: p.id))


def search(text: str = "", **conditions) -> ProblemList:
    """The problems with every word of `text` in their ID, title,
    description, topics, kind, facets or formulas, narrowed by
    `conditions` (see :meth:`ProblemList.where`):
    ``search("cylinder", kind="exam", geometry="circular cylinder")``"""
    found = all().search(text)
    return found.where(**conditions) if conditions else found


def banks() -> dict:
    """prefix -> :class:`Bank`, every bank found"""
    return dict(_library.banks())


def variants(pid: str) -> ProblemList:
    """The problems derived from problem `pid`"""
    return ProblemList(_library.variants(_library.get(pid).id))


def reload(start=None) -> None:
    """Read every bank again (after adding or editing a problem, or
    changing the working folder; `start` is the folder ``kilojoule.toml``
    is looked for from)"""
    _library.reload(start)


def validate(start=None) -> list:
    """Every problem in the banks' files, as ``(path, message)``: files
    that can't be read, IDs missing or given twice, facets the bank
    doesn't list, problem folders with no ``problem.toml``"""
    _library.reload(start, warn=False)
    return _library.issues()
