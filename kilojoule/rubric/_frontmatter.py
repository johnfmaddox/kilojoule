"""Just enough YAML front-matter handling for rubric files

kilojoule doesn't depend on PyYAML, and rubric files only need a few simple
keys (``title``, ``problems``, ``generated-by``), so this reads those
directly and otherwise leaves the front matter's text untouched.
"""

from __future__ import annotations

import re

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?\r?\n)?(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)", re.S)
_LIST_ITEM_RE = re.compile(r"^\s*-\s+(.*)$")


def split_front_matter(text):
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


def front_matter_value(front_matter, key):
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


def front_matter_without(front_matter, key):
    """The front matter's text with `key` (and any list under it) removed"""
    lines = front_matter.split("\n")
    i, _ = _key_line(lines, key)
    if i is None:
        return front_matter
    return "\n".join(lines[:i] + lines[_block_end(lines, i):])


def front_matter_with(front_matter, key, value):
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


def yaml_string(value):
    """Quote a string as a single-line YAML scalar (single quotes, so LaTeX
    backslashes need no escaping)"""
    return "'" + " ".join(str(value).split()).replace("'", "''") + "'"
