"""Just enough YAML front-matter handling for rubric files

kilojoule doesn't depend on PyYAML, and rubric files only need a few simple
keys (``title``, ``problems``, ``generated-by``), so this reads those
directly and otherwise leaves the front matter's text untouched.
"""

from __future__ import annotations

import re
from typing import Any

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?\r?\n)?(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)", re.S)
_LIST_ITEM_RE = re.compile(r"^\s*-\s+(.*)$")


def split_front_matter(text: str) -> tuple[str, str]:
    """Split a Markdown file into ``(front_matter, body)``

    :returns: the YAML between the ``---`` lines (``""`` if there isn't
        any) and the rest of the file
    """
    m = _FRONT_MATTER_RE.match(text)
    if not m:
        return "", text
    return m.group(1) or "", text[m.end():]


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"')
    return value


def _key_line(lines, key):
    pattern = re.compile(rf"^{re.escape(key)}\s*:(.*)$")
    for i, line in enumerate(lines):
        m = pattern.match(line)
        if m:
            return i, m.group(1).strip()
    return None, None


def _block_end(lines, start):
    """Index just past the list items/indented lines belonging to the key on
    line `start`"""
    end = start + 1
    while end < len(lines) and (
        _LIST_ITEM_RE.match(lines[end]) or lines[end][:1] in (" ", "\t") or not lines[end].strip()
    ):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1  # leave trailing blank lines alone
    return end


def front_matter_value(front_matter: str, key: str) -> str | list[str] | None:
    """Read a top-level key: a string for ``key: value``, a list of strings
    for a block list (``key:`` then ``- item`` lines) or a flow list
    (``key: [a, b]``), or ``None`` if the key isn't there"""
    lines = front_matter.split("\n")
    i, inline = _key_line(lines, key)
    if i is None:
        return None
    if inline:
        if inline.startswith("[") and inline.endswith("]"):
            return [_unquote(v) for v in inline[1:-1].split(",") if v.strip()]
        return _unquote(inline)
    items = []
    for line in lines[i + 1:_block_end(lines, i)]:
        m = _LIST_ITEM_RE.match(line)
        if m:
            items.append(_unquote(m.group(1)))
    return items


def front_matter_without(front_matter: str, key: str) -> str:
    """The front matter's text with `key` (and any list under it) removed"""
    lines = front_matter.split("\n")
    i, _ = _key_line(lines, key)
    if i is None:
        return front_matter
    return "\n".join(lines[:i] + lines[_block_end(lines, i):])


def front_matter_with(front_matter: str, key: str, value: str) -> str:
    """The front matter's text with `key` set to the string `value`: an
    existing `key` (and any list under it) is replaced where it stands,
    otherwise the key is added at the end"""
    new_line = f"{key}: {yaml_string(value)}"
    lines = front_matter.split("\n")
    i, _ = _key_line(lines, key)
    if i is not None:
        return "\n".join(lines[:i] + [new_line] + lines[_block_end(lines, i):])
    kept = front_matter.rstrip("\n")
    return (kept + "\n" if kept else "") + new_line + "\n"


def yaml_string(value: str) -> str:
    """Quote a string as a single-line YAML scalar (single quotes, so LaTeX
    backslashes need no escaping)"""
    return "'" + " ".join(str(value).split()).replace("'", "''") + "'"


# ------------------------------------------------- lists with options

_COMMENT_RE = re.compile(r"\s+#(?:\s.*)?$")
_OPTION_RE = re.compile(r"^([A-Za-z_]+)\s*:(?:\s+(.*))?$")


def _split_flow(text):
    """The items of a flow list's or map's inside, at its commas outside
    brackets and quotes"""
    items, depth, quote, start = [], 0, "", 0
    for i, c in enumerate(text):
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
        elif c == "," and depth == 0:
            items.append(text[start:i])
            start = i + 1
    items.append(text[start:])
    return [i.strip() for i in items if i.strip()]


def flow_value(text: str) -> str | dict[str, Any] | list[str]:
    """A YAML value on one line: ``[a, b]`` as a list, ``{k: v}`` as a
    dict, anything else as a string

    :raises ValueError: for a map entry that isn't ``key: value``
    """
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return [flow_value(v) for v in _split_flow(text[1:-1])]
    if text.startswith("{") and text.endswith("}"):
        found = {}
        for item in _split_flow(text[1:-1]):
            name, colon, value = item.partition(":")
            if not colon:
                raise ValueError(f"{item!r} in {text} should be key: value")
            found[_unquote(name)] = flow_value(value)
        return found
    return _unquote(text)


def front_matter_items(front_matter: str, key: str,
                       options: tuple[str, str, str, str, str]) -> list[str | dict[str, Any]] | None:
    """A block list whose items are strings or have `options`: a string
    for ``- P1/P1.ipynb``, a dict for ``- draw: 1`` with ``from: [...]``
    on the lines under it. A comment (`` # ...``) ends a line. An item
    whose first word isn't one of `options` is a string, colon and all.

    :returns: the items, or ``None`` if the key isn't there
    :raises ValueError: for a line that can't be read
    """
    lines = front_matter.split("\n")
    i, inline = _key_line(lines, key)
    if i is None:
        return None
    if inline:
        inline = _COMMENT_RE.sub("", " " + inline).strip()
    if inline:
        value = flow_value(inline)
        return value if isinstance(value, list) else [value]
    items, indent, last, last_indent = [], None, None, 0
    for line in lines[i + 1:_block_end(lines, i)]:
        text = _COMMENT_RE.sub("", " " + line.rstrip())[1:].rstrip()
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        here = len(text) - len(text.lstrip())
        dash = _LIST_ITEM_RE.match(text)
        if indent is None:
            indent = here
        if dash and here <= indent:
            option = _OPTION_RE.match(dash.group(1).strip())
            if option and option.group(1) in options:
                last, last_indent = option.group(1), text.index(dash.group(1))
                items.append({last: flow_value(option.group(2)) if option.group(2) else None})
            else:
                items.append(_unquote(dash.group(1)))
                last = None
            continue
        entry = items[-1] if items else None
        if not isinstance(entry, dict):
            raise ValueError(f"{key}: can't read the line {line.strip()!r}")
        if dash:  # a list under the option above it
            if entry[last] is None:
                entry[last] = []
            if not isinstance(entry[last], list):
                raise ValueError(f"{key}: can't read the line {line.strip()!r} under {last}:")
            entry[last].append(_unquote(dash.group(1)))
            continue
        option = _OPTION_RE.match(text.strip())
        if option is None:
            raise ValueError(f"{key}: can't read the line {line.strip()!r}")
        name, value = option.group(1), flow_value(option.group(2)) if option.group(2) else None
        if here > last_indent and (entry[last] is None or isinstance(entry[last], dict)):  # a map under it
            entry[last] = {**(entry[last] or {}), name: value}
            continue
        if name in entry:
            raise ValueError(f"{key}: {name}: is given twice in one entry")
        entry[name] = value
        last = name
    return items
