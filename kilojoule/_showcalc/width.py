"""
    width
    ~~~~~
    About how wide a formula is when it's set, from its LaTeX, to tell one
    that fits on a page from one that doesn't. The unit is a letter's
    width: 5.7 pt in 11 pt type, give or take a tenth for a long formula.
    The PDF export measures its rows with LaTeX itself
    (:mod:`kilojoule.export`); this is for what a notebook shows, which
    has no page and can't wait for LaTeX.
"""

from __future__ import annotations

import re

__all__ = ["PAGE", "can_be_read", "printed_width"]

#: the width of a page's text: US letter with 0.75 in margins, in 11 pt type
PAGE = 88.0

_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|\s+|.", re.S)

#: commands with an argument that isn't set, such as a color's name
_UNSEEN = {"\\color", "\\textcolor", "\\colorbox", "\\class", "\\cssId", "\\style", "\\label", "\\tag", "\\begin", "\\end"}

#: what isn't one letter wide
_WIDTHS = {
    **dict.fromkeys(("\\left", "\\right", "\\mathrm", "\\text", "\\operatorname", "\\displaystyle", "\\notag",
                     "\\underline", "\\boldsymbol", "\\mathbf", "\\dot", "\\bar", "\\vec", "\\hat", "\\,", "\\!",
                     "\\ ", "\\;", "&"), 0.0),
    **dict.fromkeys("=+-", 2.4), **dict.fromkeys(".,()[]|':;", 0.6),
    "\\cdot": 1.6, "\\times": 2.4, "\\quad": 1.8, "\\qquad": 3.6,
    **{f"\\{name}": float(len(name)) for name in ("ln", "log", "exp", "sin", "cos", "tan", "sinh", "cosh", "tanh",
                                                    "arcsin", "arccos", "arctan")},
}


def printed_width(latex: str) -> float:
    """About how wide `latex` is on one line, in letters"""
    tokens = [token for token in _TOKEN.findall(latex) if not token.isspace()]

    def run(at) -> tuple:
        """The width up to the end of the group that `at` is in"""
        total = 0.0
        while at < len(tokens) and tokens[at] != "}":
            wide, at = one(at)
            total += wide
        return total, at

    def argument(at) -> tuple:
        if at >= len(tokens):
            return 0.0, at
        if tokens[at] != "{":
            return one(at)
        total, at = run(at + 1)
        return total, at + 1

    def one(at) -> tuple:
        token = tokens[at]
        if token == "{":
            return argument(at)
        if token in ("\\frac", "\\dfrac", "\\tfrac"):
            above, at = argument(at + 1)
            below, at = argument(at)
            return max(above, below) + 0.5, at
        if token == "\\sqrt":
            inside, at = argument(at + 1)
            return inside + 1.5, at
        if token in "^_":
            script, at = argument(at + 1)
            return 0.72*script, at
        if token in _UNSEEN:
            return 0.0, argument(at + 1)[1]
        return _WIDTHS.get(token, 1.0), at + 1

    total, at = 0.0, 0
    while at < len(tokens):
        wide, at = run(at)
        total += wide
        at += 1  # past a closing brace that has no opening one
    return total


def can_be_read(latex: str) -> bool:
    """Whether a formula isn't too wide to read: a sum goes on over a
    second line of a page, but a fraction or a product can't"""
    beside = 0.95*PAGE  # with the left side, C_n =, before it
    return printed_width(latex) <= 2*PAGE and all(printed_width(term) <= beside for term in _terms(latex))


def _terms(latex: str) -> list[str]:
    """The terms of a sum, those in parentheses and braces kept whole"""
    terms, depth = [""], 0
    for token in _TOKEN.findall(latex):
        depth += (token in ("{", "\\left", "(")) - (token in ("}", "\\right", ")"))
        if token in ("+", "-") and depth == 0:
            terms.append("")
        terms[-1] += token
    return terms
