"""Where things are in a TOML file, for :mod:`kilojoule.settings`

:mod:`tomllib` gives a file's values and no positions, and only of a file
that's finished. An editor needs to know where each key and value is, and
what the cursor is in the middle of while a line is being written.

:func:`read` goes through the text once and gives each table's, key's and
value's place, stepping over what it can't read. :func:`at` reads only as
far as the cursor and says what is being written there. Neither checks the
file: ``tomllib`` does that.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from typing import Optional

__all__ = ["Entry", "Place", "read", "at", "find"]

_BARE = re.compile(r"[A-Za-z0-9_-]+")
_SPACE = re.compile(r"[ \t]*")
_WORD = re.compile(r"[^\s,\]}#]+")


@dataclass
class Entry:
    """A table's header, a key with its value, or an array's item

    :ivar path: its keys from the top of the file; an item of an array, or
        of an array of tables, is its number
    :ivar kind: ``"table"``, ``"key"`` or ``"item"``
    :ivar key: where its name is, ``(start, end)`` offsets in the text
    :ivar value: where its value is; ``None`` for a table's header
    """

    path: tuple
    kind: str
    key: tuple
    value: Optional[tuple] = None


@dataclass
class Place:
    """What is being written at the cursor

    :ivar kind: ``"header"``, ``"key"``, ``"value"`` or ``"none"`` (a
        comment, or after a finished value)
    :ivar path: the table a key or header goes in, or the key a value is
        for (an array's item is its number)
    :ivar text: what is there already of the word being written, its
        opening quote left out
    :ivar start: where that word starts, at its opening quote if it has one
    :ivar quote: its opening quote, or ``""``
    :ivar array: a header of an array of tables, ``[[``
    """

    kind: str
    path: tuple = ()
    text: str = ""
    start: int = 0
    quote: str = ""
    array: bool = False


class _End(Exception):
    """The text ended in the middle of something"""

    def __init__(self, place):
        self.place = place


class _Skip(Exception):
    """Something that isn't TOML: go on at the next line"""


class _Reader:
    def __init__(self, text):
        self.text = text
        self.pos = 0
        self.entries = []
        self.table = ()
        self.counts = {}  # the arrays of tables: how many each has so far

    def space(self, lines=False):
        """Step over blanks, and with `lines` over new lines and comments"""
        while True:
            self.pos = _SPACE.match(self.text, self.pos).end()
            if self.peek == "#" and lines:
                end = self.text.find("\n", self.pos)
                if end < 0:
                    self.pos = len(self.text)
                    raise _End(Place("none", start=self.pos))
                self.pos = end
            if not lines or self.peek not in ("\n", "\r"):
                return
            self.pos += 1

    @property
    def peek(self):
        return self.text[self.pos:self.pos + 1]

    def document(self):
        while True:
            try:
                self.space(lines=True)
                if not self.peek:
                    raise _End(Place("key", self.table, start=self.pos))
                if self.peek == "[":
                    self.header()
                else:
                    self.pair(self.table)
                self.space()
                if self.peek == "#":
                    continue
                if not self.peek:
                    raise _End(Place("none", start=self.pos))
                if self.peek not in "\r\n":
                    raise _Skip
            except _Skip:
                end = self.text.find("\n", self.pos)
                if end < 0:
                    raise _End(Place("none", start=len(self.text))) from None
                self.pos = end + 1

    def header(self):
        start = self.pos
        array = self.text.startswith("[[", start)
        self.pos += 2 if array else 1
        self.space()
        keys = self.keys(lambda before, text, at, quote: Place("header", before, text, at, quote, array))
        close = "]]" if array else "]"
        self.space()
        if not self.text.startswith(close, self.pos):
            raise _Skip
        path = self.numbered(keys, array)
        self.pos += len(close)
        self.table = path
        self.entries.append(Entry(path, "table", (start, self.pos)))

    def numbered(self, keys, array):
        """A header's path with the number of the array's table it's in"""
        path = ()
        for n, key in enumerate(keys, 1):
            path += (key,)
            if array and n == len(keys):
                self.counts[path] = self.counts.get(path, 0) + 1
            if path in self.counts:
                path += (self.counts[path] - 1,)
        return path

    def keys(self, place):
        """A dotted key's parts. `place` makes the :class:`Place` of one
        being written: from the parts before it, its text, its start and
        its quote"""
        keys = []
        while True:
            start, quote = self.pos, self.peek
            if quote in ('"', "'") and quote:
                end = self.string_end(quote)
                if end is None:
                    raise _End(place(tuple(keys), self.text[start + 1:], start, quote))
                try:
                    keys.append(next(iter(tomllib.loads(f"{self.text[start:end]} = 1"))))
                except tomllib.TOMLDecodeError:
                    raise _Skip from None
                self.pos = end
            else:
                found = _BARE.match(self.text, start)
                word = found.group() if found else ""
                self.pos = start + len(word)
                if not self.peek:
                    raise _End(place(tuple(keys), word, start, ""))
                if not word:
                    raise _Skip
                keys.append(word)
            here = self.pos
            self.space()
            if self.peek != ".":
                self.pos = here
                return keys
            self.pos += 1
            self.space()

    def pair(self, table):
        start = self.pos
        keys = self.keys(lambda before, text, at, quote: Place("key", table + before, text, at, quote))
        path, end = table + tuple(keys), self.pos
        self.space()
        if not self.peek:
            raise _End(Place("none", start=self.pos))
        if self.peek != "=":
            raise _Skip
        self.pos += 1
        entry = Entry(path, "key", (start, end))
        self.entries.append(entry)  # before its value, which may not be finished
        self.space()
        entry.value = self.value(path)

    def value(self, path):
        """Step over a value, and give where it is"""
        start, first = self.pos, self.peek
        if not first:
            raise _End(Place("value", path, start=start))
        if first in ('"', "'"):
            triple = first * 3
            quote = triple if self.text.startswith(triple, start) else first
            end = self.string_end(quote)
            if end is None:
                raise _End(Place("value", path, self.text[start + len(quote):], start, quote))
            self.pos = end
        elif first == "[":
            self.pos += 1
            number = 0
            while True:
                self.within(lambda: Place("value", path + (number,), start=self.pos))
                if self.peek == "]":
                    self.pos += 1
                    break
                item = self.value(path + (number,))
                self.entries.append(Entry(path + (number,), "item", item, item))
                number += 1
                self.within(lambda: Place("none", start=self.pos))
                if self.peek == ",":
                    self.pos += 1
                elif self.peek != "]":
                    raise _Skip
        elif first == "{":
            self.pos += 1
            while True:
                self.within(lambda: Place("key", path, start=self.pos))
                if self.peek == "}":
                    self.pos += 1
                    break
                self.pair(path)
                self.within(lambda: Place("none", start=self.pos))
                if self.peek == ",":
                    self.pos += 1
                elif self.peek != "}":
                    raise _Skip
        else:
            word = _WORD.match(self.text, start)
            if not word:
                raise _Skip
            self.pos = word.end()
            if not self.peek:
                raise _End(Place("value", path, word.group(), start))
        return start, self.pos

    def within(self, place):
        """Step over blanks and lines inside an array or inline table"""
        self.space(lines=True)
        if not self.peek:
            raise _End(place())

    def string_end(self, quote):
        """Where the string starting here ends, or ``None`` if nothing
        ends it"""
        at, basic = self.pos + len(quote), quote[0] == '"'
        while at < len(self.text):
            if basic and self.text[at] == "\\":
                at += 2
            elif self.text.startswith(quote, at):
                at += len(quote)
                for _ in range(2):  # """" closes a string that ends in a quote
                    if len(quote) == 3 and self.text.startswith(quote[0], at):
                        at += 1
                return at
            elif len(quote) == 1 and self.text[at] == "\n":
                # not closed: the rest of the file isn't in it
                raise _Skip
            else:
                at += 1
        return None


def read(text: str) -> list:
    """The :class:`Entry` of each table, key and item in `text`, in order"""
    reader = _Reader(text)
    try:
        reader.document()
    except _End:
        pass
    return [e for e in reader.entries if e.kind == "table" or e.value or e.kind == "key"]


def at(text: str, offset: int) -> Place:
    """What is being written at `offset` (a :class:`Place`)"""
    try:
        _Reader(text[:offset]).document()
    except _End as end:
        return end.place
    raise AssertionError("a document ends")


def find(entries: list[Entry], path: tuple[str | int, ...]) -> Optional[Entry]:
    """The entry at `path`, or the nearest one it's in or that's in it:
    ``("profiles", "me325")`` is ``[profiles.me325]``, or without one, the
    first ``[profiles.me325.units]``; ``None`` if there's nothing like it"""
    path = tuple(path)
    while path:
        for entry in entries:
            if entry.path == path:
                return entry
        for entry in entries:
            if entry.path[:len(path)] == path:
                return entry
        path = path[:-1]
    return None
