# -*- coding: utf-8 -*-
"""Read the rows of a solver's report from a cell's output, for the tests."""

import re


def block(output) -> str:
    """The equations of the last report in `output`, with the environment
    they're in: a ``gather`` where it has steps, else an ``align``"""
    report = output[output.rindex("**Solved**"):]
    return re.search(r"\\begin\{(gather|align)\}.*?\\end\{\1\}", report, re.S).group(0)


def rows(output, notes_beside=False) -> list:
    """The rows of the last report in `output`, ``left = right``. One that
    goes on from the row above starts at its equals sign. A note that had
    no room beside its formula is on a row of its own, or at the end of the
    formula's with `notes_beside`."""
    written = re.sub(r"\\(?:begin|end)\{(?:gather|align|aligned)\}", "", block(output))
    found = [row.replace("\\notag", "").replace("&", "").strip() for row in re.split(r"\\\\\s*\n", written)]
    if notes_beside:
        for index in reversed([index for index, row in enumerate(found) if row.startswith(r"\qquad \text{(")]):
            found[index - 1:index + 1] = [f"{found[index - 1]} {found[index]}"]
    return found
