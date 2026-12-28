"""Numbered copies of an exam (roadmap feature 20, step 9, D115-D118)

Each copy is the same exam with a number of its own: five digits, four
random and a check digit (Damm's), printed with its QR code,
``KJ1C/<key>/<number>``, at the top right of every page and large on the
cover. The numbers aren't in printing order or tied to the roster, so a
grader learns nothing from one, and a misread or miswritten number fails
its check.
"""

from __future__ import annotations

import random
from typing import Iterable, List, Optional, TYPE_CHECKING

from ._worksheet import CODE_VERSION

if TYPE_CHECKING:
    import types

# Damm's quasigroup of order 10 (H. M. Damm, 2004): one check digit catches
# every single-digit error and every swap of adjacent digits
_DAMM = (
    (0, 3, 1, 7, 5, 9, 8, 6, 4, 2),
    (7, 0, 9, 2, 1, 5, 4, 8, 6, 3),
    (4, 2, 0, 6, 8, 7, 1, 3, 5, 9),
    (1, 7, 5, 0, 9, 8, 3, 4, 2, 6),
    (6, 1, 2, 3, 0, 4, 5, 9, 7, 8),
    (3, 6, 7, 4, 2, 0, 9, 5, 8, 1),
    (5, 8, 6, 9, 7, 2, 0, 1, 3, 4),
    (8, 9, 4, 5, 3, 6, 2, 0, 1, 7),
    (9, 4, 3, 8, 6, 1, 7, 2, 0, 5),
    (2, 5, 8, 1, 4, 3, 6, 7, 9, 0),
)


def damm_digit(digits: str) -> str:
    """The Damm check digit of a string of digits"""
    interim = 0
    for d in digits:
        interim = _DAMM[interim][int(d)]
    return str(interim)


def valid_copy_number(number: str | None) -> bool:
    """Whether `number` is a copy number: five digits whose check digit
    is right"""
    number = str(number)
    return len(number) == 5 and number.isdigit() and damm_digit(number) == "0"


def copy_numbers(count: int, keep: Iterable[str] = (), rng: Optional[random.Random] = None) -> List[str]:
    """`count` copy numbers: those in `keep` first (an earlier build's, so
    copies already printed stay valid), then new ones, all different

    :param rng: the random source (default: the system's)
    """
    rng = rng or random.SystemRandom()
    numbers = [str(n) for n in keep if valid_copy_number(n)][:count]
    taken = set(numbers)
    while len(numbers) < count:
        body = str(rng.randint(1000, 9999))
        number = body + damm_digit(body)
        if number not in taken:
            taken.add(number)
            numbers.append(number)
    return numbers


#: the cell a numbered exam's student version gets, for the student's copy number
COPY_CELL = """Copy = 0  # your exam's copy number: the five digits at the top right of its pages
from kilojoule.assignments import check_copy
check_copy(Copy)"""
#: what check_copy says when the number isn't typed in (kilojoule.assignments._run expects it)
TYPE_COPY = "Type your exam's copy number in Copy above"


def check_copy(number: str | int | types.EllipsisType) -> None:
    """Check the copy number a student typed into their exam's notebook
    (``Copy = 48217``), and show it

    :raises ValueError: when it's left at 0, or fails its check digit (a
        digit mistyped, or two swapped)
    """
    text = str(number).strip()
    if number is None or number is ... or text in ("", "0", "..."):
        raise ValueError(f"{TYPE_COPY}: the five digits at the top right of your exam's pages")
    if not valid_copy_number(text):
        raise ValueError(f"{text} isn't a copy number: check it against the five digits at the top right of "
                         "your exam's pages")
    try:
        from IPython.display import Markdown, display

        display(Markdown(f"Copy {text}"))
    except ImportError:  # pragma: no cover - IPython comes with Jupyter
        print(f"Copy {text}")


def copy_code(key: str, number: str) -> str:
    """A copy's QR code, as ``kjworksheet.sty`` prints it:
    ``KJ1C/<key>/<number>``"""
    return f"{CODE_VERSION}C/{key}/{number}"


def copies_latex(latex: str, numbers: List[str], names: Optional[List[str]] = None,
                 bodies: Optional[List[str]] = None) -> str:
    """The LaTeX of a worksheet's numbered copies, from its own (with its
    codes on): the document's body once for each copy, after
    ``\\kjstartcopy``, which sets the copy's number (and name, with a
    roster) and starts its pages' numbers again

    :param bodies: each copy's own body, when they differ (versions,
        drawn problems: D134)
    """
    from ._worksheet import _inline_latex

    head, sep, rest = latex.partition("\\begin{document}")
    body, end, tail = rest.rpartition("\\end{document}")
    if not sep or not end:
        raise ValueError("the worksheet's LaTeX has no \\begin{document} ... \\end{document}")
    lines = [head.rstrip("\n"), sep]
    for k, number in enumerate(numbers):
        name = names[k] if names else ""
        lines += ["", f"\\kjstartcopy[{_inline_latex(name)}]{{{number}}}", (bodies[k] if bodies else body).strip("\n")]
    lines += ["", end, ""]
    return "\n".join(lines)
