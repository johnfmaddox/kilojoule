"""Changing one setting in a notebook's ``setup()`` call, as it's written

The rest of the cell stays as it was, comments and line breaks too: a
value is replaced where it stands, and a new one goes after the last,
on a line of its own if the others have one.
"""

from __future__ import annotations

import ast
import json
from typing import Any

#: the sections ``setup()`` takes a dict of settings for
SECTIONS = ("display", "styles", "solver", "optimize", "uncertainty", "devices")


class _Source:
    """A cell's text, with the places Python's parser gives turned into places in it"""

    def __init__(self, text):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))

    def at(self, line, column):
        """The place of a line (from 1) and a column counted in UTF-8's bytes"""
        return self.starts[line - 1] + len(self.lines[line - 1].encode()[:column].decode())

    def span(self, node):
        return self.at(node.lineno, node.col_offset), self.at(node.end_lineno, node.end_col_offset)

    def line_start(self, place):
        return max(s for s in self.starts if s <= place)

    def line_end(self, place):
        """The end of the line a place is on, before its line break"""
        start = self.line_start(place)
        return start + len(self.lines[self.starts.index(start)].rstrip("\r\n"))

    def begins_line(self, place):
        return not self.text[self.line_start(place):place].strip()

    def next_line(self, place):
        return next((s for s in self.starts if s > place), len(self.text))

    def comma(self, place, end):
        """Where the first comma between two places ends, or ``None``: one in a comment isn't one"""
        while place < end:
            if self.text[place] == "#":
                place = self.line_end(place)
            elif self.text[place] == ",":
                return place + 1
            else:
                place += 1
        return None


def put(text: str, call: ast.Call, key: str, value: Any = None) -> str:
    """A cell's text with one setting of its ``setup()`` call changed

    :param text: the cell's text
    :param call: the call, whose arguments are all written out
    :param key: the setting, as :data:`kilojoule.params` names it
    :param value: its value; ``None`` takes the setting out of the call
    :returns: the text; as it was, if there's nothing to take out
    """
    section, _, name = key.partition(".")
    source = _Source(text)
    if any(k.arg is None for k in call.keywords):
        raise ValueError("setup() takes some of its settings from a variable (**): change this one there")
    arguments = sorted([*call.args, *call.keywords], key=lambda a: (a.lineno, a.col_offset))
    spans = [source.span(a) for a in arguments]
    end = source.span(call)[1] - 1  # the closing parenthesis
    given = next((k for k in call.keywords if k.arg == section), None)
    entry = f"{json.dumps(name)}: {_written(value)}"
    if given is None or not isinstance(given.value, ast.Dict):  # (display=None sets nothing)
        if value is None:
            return text
        if given is not None:
            start, stop = source.span(given.value)
            return f"{text[:start]}{{{entry}}}{text[stop:]}"
        return _added(source, spans, end, f"{section}={{{entry}}}")
    entries = [(source.span(k)[0], source.span(v)[1]) for k, v in zip(given.value.keys, given.value.values)]
    # the last of two alike is the one Python keeps
    found = next((i for i in reversed(range(len(entries))) if ast.literal_eval(given.value.keys[i]) == name), None)
    close = source.span(given.value)[1] - 1  # the dict's closing brace
    if value is None:
        if found is None:
            return text
        if len(entries) == 1:
            return _removed(source, spans, arguments.index(given), end)
        return _removed(source, entries, found, close)
    if found is None:
        return _added(source, entries, close, entry)
    start, stop = source.span(given.value.values[found])
    return text[:start] + _written(value) + text[stop:]


def _written(value):
    """A value as Python writes it, with double quotes"""
    return json.dumps(value, ensure_ascii=False) if isinstance(value, str) else repr(value)


def _added(source, spans, close, new):
    """The text with `new` after the last of an argument list's or a dict's entries

    :param spans: where each entry starts and ends
    :param close: where the closing bracket is
    """
    text = source.text
    if not spans:
        return text[:close] + new + text[close:]
    start, end = spans[-1]
    if not source.begins_line(start):  # on one line: so is the new one
        return f"{text[:end]}, {new}{text[end:]}"
    comma = source.comma(end, close)
    indent = text[source.line_start(start):start]
    after = end if comma is None else comma
    line = source.line_end(after)
    if line > close:  # the bracket's on the same line
        line = after
    before = text[:end] + ("," if comma is None else "") + text[end:line]
    broken = "\r\n" if "\r\n" in text else "\n"
    return f"{before}{broken}{indent}{new}" + ("" if comma is None else ",") + text[line:]


def _removed(source, spans, i, close):
    """The text without entry `i`, and without the comma and the comment that go with it"""
    text = source.text
    start, end = spans[i]
    if i + 1 < len(spans):
        return text[:start] + text[spans[i + 1][0]:]
    comma = source.comma(end, close)
    after = end if comma is None else comma
    line = source.line_end(after)
    if source.begins_line(start) and line <= close and text[after:line].strip()[:1] in ("", "#"):  # the line is all its own
        return text[:source.line_start(start)] + text[source.next_line(line):]
    if i and "#" not in text[spans[i - 1][1]:start]:  # the bracket goes after the one before
        return text[:spans[i - 1][1]] + text[end:]
    return text[:start] + text[after:].lstrip(" ")
