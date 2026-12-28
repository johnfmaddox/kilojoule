"""Snippets as VS Code writes them: text with stops that Tab goes to

``${1:x}`` is a stop filled in with ``x``; a second ``${1:…}`` or ``$1``
says the same as the first; ``${2|a,b|}`` is a list to pick from; ``$0`` is
where the cursor ends. ``\\$``, ``\\}`` and ``\\\\`` are the characters
themselves.
"""

from __future__ import annotations

import re

_STOP = re.compile(r"""\\(?P<escaped>[\\$},|])
                     | \$\{(?P<choice>\d+)\|(?P<items>(?:\\.|[^|\\])*)\|\}
                     | \$\{(?P<stop>\d+)(?::(?P<default>(?:\\.|[^}\\])*))?\}
                     | \$(?P<bare>\d+)""", re.X | re.S)


def escape(text: str, more: str = "") -> str:
    """`text` as a snippet writes it"""
    return re.sub(rf"([\\$}}{re.escape(more)}])", r"\\\1", text)


def _plain(text):
    return re.sub(r"\\(.)", r"\1", text, flags=re.S)


def stops(snippet: str) -> dict[int, str]:
    """The stops' numbers, each with what it's filled in with"""
    found = {}
    for m in _STOP.finditer(snippet):
        if m["escaped"]:
            continue
        number, value = int(m["choice"] or m["stop"] or m["bare"]), m["default"]
        if m["choice"]:
            value = re.match(r"(?:\\.|[^,\\])*", m["items"], re.S).group(0)
        if value is not None:
            found[number] = found.get(number) or _plain(value)
        else:
            found.setdefault(number, "")
    return found


def text_of(snippet: str) -> str:
    """A snippet's text, each stop replaced by what it's filled in with"""
    values = stops(snippet)

    def fill(m):
        if m["escaped"]:
            return m["escaped"]
        return values[int(m["choice"] or m["stop"] or m["bare"])]

    return _STOP.sub(fill, snippet)
