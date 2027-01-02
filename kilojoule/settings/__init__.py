r"""The settings files that apply to a notebook, and checking them

kiloJoule reads its settings from ``kilojoule.toml`` files: the one in a
notebook's folder and those in the folders above it, such as a course's,
and your own. This module says which there are and what's in them, checks
them without running a notebook, and tells an editor what can go where the
cursor is::

    kilojoule settings                    # the files for this folder
    kilojoule settings files "Homework 3"
    kilojoule settings check              # check those files
    kilojoule settings check HT/bank.toml
    kilojoule settings check ME325-2027sp.md
    kilojoule settings schema problem.toml > problem.schema.json

:func:`check` also reads a problem bank's ``bank.toml``, a problem's
``problem.toml`` and a grading folder's ``grading.toml``. It uses the checks kiloJoule makes when it reads the
files, so it finds what :func:`kilojoule.setup` would stop at, and what
kiloJoule passes over without a word: a ``[display]`` section in a course's
file, for example, which applies only from a profile or your own file.

The settings themselves are :data:`kilojoule.params`.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import tomllib
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

from . import _toml
from .._params import (_show_keys, AUTO_SECTIONS, CONFIG_FILE, DEFINITION_SECTIONS, PROFILE_ONLY_SECTIONS, TOOL_SECTIONS,
                      ParameterError, config_dir, definition_files, params)

__all__ = ["files", "check", "schema", "complete", "hover", "template", "SettingsFile", "Finding", "FILES"]

#: the files this module knows
FILES = (CONFIG_FILE, "bank.toml", "problem.toml", "grading.toml")


def _own(path):
    """Whether `path` is the user's own ``kilojoule.toml``"""
    try:
        return Path(path).resolve() == (config_dir() / CONFIG_FILE).resolve()
    except OSError:
        return False


# ------------------------------------------------------------ places in a text


class _Lines:
    """Offsets in a text as lines and columns, both from 0, and back. A
    column counts as an editor does, a character outside the usual ones
    (an emoji) as two"""

    def __init__(self, text):
        self.text = text
        self.starts = [0, *(m.end() for m in re.finditer("\n", text))]

    def place(self, offset) -> Tuple[int, int]:
        line = bisect_right(self.starts, offset) - 1
        before = self.text[self.starts[line]:offset]
        return line, len(before) + sum(c > "\uffff" for c in before)

    def offset(self, line, column) -> int:
        if line >= len(self.starts):
            return len(self.text)
        at = self.starts[line]
        while column > 0 and at < len(self.text) and self.text[at] != "\n":
            column -= 2 if self.text[at] > "\uffff" else 1
            at += 1
        return at


@dataclass
class Finding:
    """Something wrong with a settings file

    :ivar message: what, and what to do about it
    :ivar severity: ``"error"``, or ``"warning"`` for what kiloJoule passes
        over
    :ivar start: where, ``(line, column)``, both from 0
    :ivar end: where that ends
    """

    message: str
    severity: str = "error"
    start: Tuple[int, int] = (0, 0)
    end: Tuple[int, int] = (0, 0)

    def __str__(self):
        return f"line {self.start[0] + 1}: {self.message}"


# ------------------------------------------------------------ checking


class _Notes:
    """What's found wrong, by the keys it's at"""

    def __init__(self):
        self.found = []

    def __call__(self, message, *at, severity="error", part="value"):
        self.found.append((str(message), at, severity, part))


def check(path: str | Path, text: str | None = None) -> List[Finding]:
    """What's wrong with a settings file::

        from kilojoule import settings

        text = '[profiles.me325]\\nunits = { system = "metric", T = "degC" }'
        for finding in settings.check("kilojoule.toml", text):
            print(finding)
        # line 2: 'metric' isn't a unit system. The choices are 'SI', 'kSI', 'USCS'.
        settings.check("kilojoule.toml")   # the file in this folder, as saved: [] if nothing is wrong

    It reads a ``kilojoule.toml``, ``bank.toml``, ``problem.toml`` or
    ``grading.toml``, or a course or assignment file.

    :param path: the file. It needn't exist if `text` is given, but the
        folder it's in still matters
    :param text: what the file says, when that isn't saved yet
    :returns: what's wrong, in the order it's in the file; an empty list
        if nothing is
    :raises ValueError: if it isn't one of the files named in
        :data:`FILES`
    """
    path = Path(path).absolute()
    markdown = path.suffix.lower() == ".md"
    if path.name not in FILES and not markdown:
        raise ValueError(f"{path.name} isn't a settings file kiloJoule checks: they are {', '.join(FILES)}, and course "
                         "and assignment files (.md)")
    if text is None:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ValueError(f"There's no file {str(path)!r}") from None
    lines = _Lines(text)
    if markdown:
        return _check_markdown(path, text, lines)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        return [_syntax(error, text, lines)]
    if path.name != CONFIG_FILE and data and not data.keys() & schema(path.name)["properties"].keys():
        return []  # another program's file of the same name
    note = _Notes()
    {CONFIG_FILE: _check_settings, "bank.toml": _check_bank, "problem.toml": _check_problem,
     "grading.toml": _check_grading_folder}[path.name](data, path, note)
    return _placed(note, _toml.read(text), lines)


def _check_markdown(path, text, lines):
    """A course file or an assignment file, by its front matter"""
    from ..course import _check as _course_check

    kind = _course_check.kind(text)
    if not kind:
        raise ValueError(f"{path.name} isn't a course file (contents:) or an assignment file (problems:)")
    broken = _course_check.yaml_error(text)
    if broken:
        message, offset = broken
        line = lines.place(offset)[0]
        return [Finding(message, "error", (line, 0), lines.place(_line_end(text, lines.starts[line])))]
    note = _Notes()
    (_course_check.check_course if kind == "course" else _course_check.check_assignment)(path, text, note)
    return _placed(note, _course_check.entries(text), lines)


def places(path: str | Path) -> dict:
    """The line, from 0, of each key and list item of a course or
    assignment file's front matter, by its path"""
    from ..course import _check as _course_check

    text = Path(path).read_text(encoding="utf-8")
    lines = _Lines(text)
    return {entry.path: lines.place(entry.key[0])[0] for entry in _course_check.entries(text)}


def _line_end(text, start):
    end = text.find("\n", start)
    return start + len(text[start:end if end >= 0 else len(text)].rstrip())


def _placed(note, entries, lines) -> List[Finding]:
    """What was noted, by where it is in the file"""
    found = []
    for message, at, severity, part in note.found:
        entry = _toml.find(entries, at)
        exact = entry is not None and entry.path == tuple(at)
        span = (0, 0) if entry is None else entry.value if exact and part == "value" and entry.value else entry.key
        found.append(Finding(message, severity, lines.place(span[0]), lines.place(span[1])))
    return sorted(found, key=lambda f: f.start)


def _syntax(error, text, lines):
    """What :mod:`tomllib` stopped at"""
    at = min(getattr(error, "pos", 0), len(text))
    line, _ = lines.place(at)
    start = lines.starts[line]
    shown = text[start:_line_end(text, start)]
    message = getattr(error, "msg", str(error))
    hint = ""
    if re.match(r"\s*[\w.\"-]+\s*=\s*(True|False)\b", shown):
        hint = " (TOML writes true and false)"
    elif re.match(r"\s*[\w.\"-]+\s*=\s*[A-Za-z]", shown) and not re.search(r"=\s*(true|false|inf|nan)\b", shown):
        hint = " (text goes in quotes)"
    return Finding(f"This isn't valid TOML: {message[:1].lower()}{message[1:]}{hint}", "error",
                   (line, 0), lines.place(start + len(shown)))


def _close(name, choices):
    found = difflib.get_close_matches(str(name), [str(c) for c in choices], n=1)
    return f" Did you mean {found[0]!r}?" if found else ""


def _check_settings(data, path, note):
    own = _own(path)
    for section, values in data.items():
        if section in ("profiles", "conventions"):
            if not isinstance(values, dict):
                note(f"[{section}] holds tables, as [{section}.<name>]", section)
                continue
            for name, definition in values.items():
                (_check_profile if section == "profiles" else _check_convention)(name, definition, data, path, note)
                _check_same(section, name, definition, path, note)
        elif section in TOOL_SECTIONS:
            if not isinstance(values, dict):
                note(f"{section} must be a table, [{section}]", section)
                continue
            _TOOLS[section](values, path, own, note)
        elif section in AUTO_SECTIONS or section in PROFILE_ONLY_SECTIONS:
            _check_loose(section, values, own, note)
        else:
            known = (*DEFINITION_SECTIONS, *TOOL_SECTIONS, *AUTO_SECTIONS)
            note(f"kiloJoule has no section [{section}].{_close(section, known)} The sections are {', '.join(known)}.",
                 section, part="key")


def _check_loose(section, values, own, note):
    """A section of settings at the top of a file"""
    from .._setup import _PROFILE_KEYS

    if section in PROFILE_ONLY_SECTIONS:
        note(f"[{section}] can change results, so it applies only from a profile a notebook names: "
             f"[profiles.<name>.{section}]" + (". setup() stops at it here." if own else ". Here it does nothing."),
             section, part="key", severity="error" if own else "warning")
    elif section == "nomenclature":
        pass  # setup() reads a course's nomenclature from its own file, as it finds its formulas
    elif not own:
        instead = (f"in a profile, [profiles.<name>.{section}], or in" if section in _PROFILE_KEYS else "in")
        note(f"[{section}] does nothing here: only your own settings file applies it by itself. "
             f"Put it {instead} your own file, {config_dir() / CONFIG_FILE}.", section, part="key", severity="warning")
    _check_section(section, values, (section,), note)


def _check_section(section, values, at, note):
    """The settings of a section, each with its own check"""
    from .._params import _SECTIONS

    if not isinstance(values, dict):
        note(f"{section} must be a table, [{'.'.join(at)}]", *at)
        return
    for key, value in values.items():
        here = (*at, key)
        if section == "matplotlib" and isinstance(value, dict):
            inside = next(iter(value), "dpi")
            note(f"matplotlib's names go in quotes: \"{key}.{inside}\" = …", *here, part="key")
        elif section in _SECTIONS:
            _try(note, here, _SECTIONS[section].check, key, value)
        elif f"{section}.{key}" not in params:
            try:
                params._locate(f"{section}.{key}")
            except ParameterError as error:
                note(error, *here, part="key")
        elif f"{section}.{key}" == "properties.convention":
            pass  # may be one a file defines: _check_profile looks
        else:
            full = f"{section}.{key}"
            _try(note, here, params._checked, full, params._parameters[full].check, value)


def _try(note, at, function, *arguments):
    try:
        return function(*arguments)
    except ValueError as error:
        note(error, *at)


def _check_profile(name, definition, data, path, note):
    from .. import _setup

    at = ("profiles", name)
    if not isinstance(definition, dict):
        note(f"A profile is a table, [profiles.{name}]", *at)
        return
    for key, value in definition.items():
        here = (*at, key)
        if key not in _setup._PROFILE_KEYS:
            note(f"A profile can't set {key!r}.{_close(key, _setup._PROFILE_KEYS)} "
                 f"It can set {', '.join(_setup._PROFILE_KEYS)}.", *here, part="key")
        elif key == "preset":
            _try(note, here, _setup._choose, value, _setup.PRESETS, "preset")
        elif key == "units":
            _check_units(value, here, note)
        elif key == "convention":
            _check_convention_name(value, here, data, path, note)
        elif key == "textbook":
            _check_textbook(value, here, path, note)
        elif key == "aliases":
            _try(note, here, params._parameters["properties.aliases"].check, value)
        elif key == "worksheet":
            if not isinstance(value, dict):
                note(f"worksheet must be a table, [profiles.{name}.worksheet]", *here)
                continue
            for item, text in value.items():
                if item not in ("style", "preamble"):
                    note(f"A profile's worksheet has style and preamble, not {item!r}.", *here, item, part="key",
                         severity="warning")
                elif not isinstance(text, str):
                    note(f"{item} must be text, not {text!r}", *here, item)
        else:
            _check_section(key, value, here, note)
            if key == "properties" and isinstance(value, dict) and "convention" in value:
                _check_convention_name(value["convention"], (*here, "convention"), data, path, note)


def _check_units(value, at, note):
    from .. import _setup

    table = {"system": value} if isinstance(value, str) else value
    if not isinstance(table, dict):
        note('units takes system and T, e.g. units = { system = "kSI", T = "degC" }', *at)
        return

    def place(key):
        return at if isinstance(value, str) else (*at, key)

    system = table.get("system")
    if system is not None:
        system = _try(note, place("system"), _setup._choose, system, _setup.SYSTEMS, "unit system")
    for key, given in table.items():
        if key == "T" and system:
            _try(note, place("T"), _setup._temperature, given, system)
        elif key == "T":
            known = {t for allowed in _setup._TEMPERATURES.values() for t in allowed}
            if _setup._TEMPERATURE_ALIASES.get(given, given) not in known:
                note(f"T = {given!r} isn't a temperature unit: use K, degC, degR or degF.", *place("T"))
        elif key != "system":
            note(f"units takes system and T, not {key!r}.{_close(key, ('system', 'T'))}", *place(key), part="key")


def _check_textbook(value, at, path, note):
    from ._schema import _textbooks

    books = _try(note, at, params._parameters["formulas.textbooks"].check, value)
    known = _textbooks(path.parent)
    for book in books or ():
        if book not in known:
            note(f"There's no textbook {book!r}.{_close(book, known)} Textbooks: {', '.join(known) or 'none'}. A "
                 "course's own goes in formulas/textbooks/<name>/ beside a kilojoule.toml.", *at)


def _defined(kind, path, data):
    """The profiles or conventions `path` can name: its own, and those of
    the files a notebook beside it would find"""
    found = set(data.get(kind) or ())
    for file in definition_files(path.parent):
        table = {} if file.resolve() == path.resolve() else (_read(file) or {}).get(kind)
        found.update(table if isinstance(table, dict) else ())
    return found


def _read(path) -> Optional[dict]:
    try:
        return tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _check_convention_name(value, at, data, path, note):
    from ..conventions import BUILT_IN

    if not isinstance(value, str):
        note(f"convention must be a convention's name, such as \"standard\", not {value!r}", *at)
        return
    known = [*BUILT_IN, *sorted(_defined("conventions", path, data))]
    if value not in known:
        note(f"There's no convention {value!r}.{_close(value, known)} The conventions are {', '.join(known)}; "
             f"[conventions.{value}] would define it.", *at)


def _check_convention(name, definition, data, path, note):
    from .. import conventions

    at = ("conventions", name)
    if name in conventions.BUILT_IN or not isinstance(definition, dict):
        _try(note, at, _shorter, conventions.parse, name, definition)
        return
    for key, value in definition.items():  # one at a time, to say which
        _try(note, (*at, key), _shorter, conventions.parse, name, {key: value})


def _shorter(parse, name, definition):
    try:
        return parse(name, definition)
    except ValueError as error:  # it says where it is, and so does the mark in the file
        raise ValueError(re.sub(rf"^\[conventions\.{re.escape(name)}\](: |, | )", "", str(error))) from None


def _check_same(kind, name, definition, path, note):
    """A name two of a notebook's files define differently stops setup()"""
    for file in definition_files(path.parent):
        if file.resolve() == path.resolve():
            continue
        table = (_read(file) or {}).get(kind)
        if isinstance(table, dict) and name in table and table[name] != definition:
            note(f"{file} defines the {kind[:-1]} {name!r} differently, and a notebook that names it will stop. "
                 "Make them the same, or rename one.", kind, name, part="key")


def _unknown_keys(section, values, known, note):
    for key in values:
        if key not in known:
            note(f"[{section}] has no {key!r}.{_close(key, known)} It has {', '.join(known)}.", section, key, part="key",
                 severity="warning")


def _check_homework(values, path, own, note):
    from ..homework import FORMATS, SHOWN, is_web_page

    if own:
        note("[homework] is read from a course's kilojoule.toml, not from your own settings file.", "homework", part="key",
             severity="warning")
    _unknown_keys("homework", values, ("format", *SHOWN, "turn_in", "pages"), note)
    if "format" in values and values["format"] not in FORMATS:
        note(f"format is one of {', '.join(FORMATS)}, not {values['format']!r}.", "homework", "format")
    for key in SHOWN:
        if key in values and not isinstance(values[key], bool):
            note(f"{key} is true or false, not {values[key]!r}.", "homework", key)
    if "turn_in" in values and not is_web_page(values["turn_in"]):
        note(f"turn_in is a web address, https://..., not {values['turn_in']!r}.", "homework", "turn_in")
    pages = values.get("pages", {})
    if not isinstance(pages, dict):
        note("pages is a table, [homework.pages], of web addresses by assignment.", "homework", "pages")
        return
    for name, page in pages.items():
        if not is_web_page(page):
            note(f"An assignment's page is a web address, https://..., not {page!r}.", "homework", "pages", name)


def _check_problems(values, path, own, note):
    from ..problems._bank import _bank_folders

    _unknown_keys("problems", values, ("banks",), note)
    listed = values.get("banks", [])
    if not isinstance(listed, (str, list)):
        note("banks is a list of folders", "problems", "banks")
        return
    for n, entry in enumerate([listed] if isinstance(listed, str) else listed):
        at = ("problems", "banks") if isinstance(listed, str) else ("problems", "banks", n)
        if not isinstance(entry, str):
            note(f"A bank is a folder's path, not {entry!r}", *at)
            continue
        folder = path.parent / Path(os.path.expanduser(entry))
        if not folder.is_dir():
            note(f"There's no folder {str(folder)!r}. A path is relative to this file.", *at, severity="warning")
        elif not _bank_folders(folder):
            note(f"{entry} has no bank.toml, nor does a folder in it.", *at, severity="warning")


def _check_grading(values, path, own, note):
    from ..rubric._autoscore import _close as share

    _unknown_keys("grading", values, ("close",), note)
    if "close" in values:
        try:
            share(values["close"])
        except (TypeError, ValueError):
            note('close is a share or a percentage, as in 0.02 or "2%"', "grading", "close")


def _check_walkthrough(values, path, own, note):
    from ..walkthrough import DEFAULT_THEMES, find_theme, themes

    if own:
        note("[walkthrough] is read from a course's kilojoule.toml, not from your own settings file.", "walkthrough",
             part="key", severity="warning")
    _unknown_keys("walkthrough", values, ("theme", "typing"), note)
    theme = values.get("theme", "")
    if not isinstance(theme, str):
        note(f"theme is a theme's name, not {theme!r}.", "walkthrough", "theme")
    elif theme.strip().lower() not in DEFAULT_THEMES and not find_theme(theme, path.parent):
        note(f"There's no theme {theme!r}: themes/{theme}.css isn't in {path.parent} or a folder above it, and those that "
             f"come with kiloJoule are {', '.join(themes())}.", "walkthrough", "theme", severity="warning")
    if "typing" in values and not isinstance(values["typing"], bool):
        note(f"typing is true or false, not {values['typing']!r}.", "walkthrough", "typing")


_TOOLS = {"homework": _check_homework, "problems": _check_problems, "grading": _check_grading,
          "walkthrough": _check_walkthrough}


def _check_bank(data, path, note):
    from ..problems._bank import read_bank

    bank, found = read_bank(path.parent, "listed", data)
    _bank_notes(bank, found, note)


def _check_grading_folder(data, path, note):
    from ..grading._folder import check_grading

    check_grading(data, path, note)


def _check_problem(data, path, note):
    from ..problems._bank import enclosing_bank, read_bank, read_problem
    from ..problems._vary import VaryError, _read_sets, _toml_spec

    root = enclosing_bank(path.parent)
    bank = read_bank(root, "listed")[0] if root else None
    problem, found = read_problem(path, bank, data)
    _bank_notes(problem, found, note)
    if root is None:
        note("This problem isn't in a bank: no folder above it has a bank.toml.", "id", severity="warning")
    vary = data.get("vary", {})
    if not isinstance(vary, dict):
        note("vary must be a table, [vary]", "vary")
        return
    for name, entry in vary.items():
        try:
            _read_sets(entry, "vary") if name == "sets" else _toml_spec(name, entry, "vary")
        except VaryError as error:
            note(str(error).removeprefix("vary: "), "vary", name)


def _bank_notes(made, found, note):
    for n, (_, message) in enumerate(found):
        if message.startswith(("has ", "is ", "needs ")):  # said of the file
            message, at = f"It {message}", message.at
        else:
            at = getattr(message, "at", ())
        # what kept the file from being used is the last thing found
        stopped = made is None and n == len(found) - 1
        note(message, *at, severity="error" if stopped else "warning")


# ------------------------------------------------------------ the files that apply


@dataclass
class Section:
    """A table of a settings file, for a list of what's in it

    :ivar path: its keys, ``("profiles", "me325")``
    :ivar text: what it sets, on one line
    :ivar line: its line, from 0
    :ivar applies: ``False`` for a section kiloJoule passes over
    """

    path: Tuple[str, ...]
    text: str = ""
    line: int = 0
    applies: bool = True

    @property
    def name(self) -> str:
        return ".".join(self.path)


@dataclass
class SettingsFile:
    """A ``kilojoule.toml`` that applies to a folder's notebooks

    :ivar path: the file
    :ivar own: the user's own
    :ivar sections: what's in it, a list of :class:`Section`
    :ivar findings: what's wrong with it, a list of :class:`Finding`
    """

    path: Path
    own: bool = False
    sections: List[Section] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)


def files(folder: str | Path | None = None) -> List[SettingsFile]:
    """The ``kilojoule.toml`` files that apply to a folder's notebooks::

        from kilojoule import settings

        for file in settings.files():   # for the folder the notebook is in
            print(file.path, [section.name for section in file.sections])
        # the course's kilojoule.toml, with ['profiles.me325', 'homework'], say
        settings.files("Homework 3")    # for another folder

    :param folder: the folder (default: the one you're working in)
    :returns: the files, the nearest to the folder first and your own
        last
    """
    return [read(path) for path in definition_files(folder)]


def read(path: str | Path) -> SettingsFile:
    """What's in a ``kilojoule.toml``, and what's wrong with it"""
    path = Path(path)
    file = SettingsFile(path, _own(path))
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        file.findings.append(Finding(f"It can't be read: {error}"))
        return file
    file.findings = check(path, text)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return file
    entries, lines = _toml.read(text), _Lines(text)

    def add(at, values, applies=True):
        entry = _toml.find(entries, at)
        file.sections.append(Section(at, _summary(values), lines.place(entry.key[0])[0] if entry else 0, applies))

    for section, values in data.items():
        if section in DEFINITION_SECTIONS and isinstance(values, dict):
            for name, definition in values.items():
                add((section, name), definition)
        else:
            add((section,), values, section in (TOOL_SECTIONS if not file.own else (*TOOL_SECTIONS, *AUTO_SECTIONS)))
    return file


def toml_text(value: Any) -> str:
    """A value as TOML writes it, on one line"""
    from ._schema import _plain

    value = _plain(value)
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{toml_key(k)} = {toml_text(v)}" for k, v in value.items()) + " }" if value else "{}"
    if isinstance(value, list):
        return "[" + ", ".join(map(toml_text, value)) + "]"
    if value is None:
        return "not set"
    if isinstance(value, (bool, int, float, str)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)  # a date


def toml_key(name: str) -> str:
    """A key as TOML writes it: in quotes if it has to be"""
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name, ensure_ascii=False)


def _summary(values, width=90) -> str:
    """What a table sets, on one line: a long text by its name alone"""
    if not isinstance(values, dict):
        return toml_text(values)
    parts = []
    for key, value in values.items():
        text = toml_text(value)
        parts.append(f"{key} = {text}" if len(text) <= 40 else key)
    text = ", ".join(parts)
    return text if len(text) <= width else text[:width - 1].rstrip(", ") + "…"


# ------------------------------------------------------------ what a notebook uses


@dataclass
class Applied:
    """A setting that isn't at its default in a notebook, and where it's
    from

    :ivar key: its name in :data:`kilojoule.params`
    :ivar value: its value, as TOML writes it
    :ivar doc: what it's for
    :ivar source: ``"setup()"``, ``"profile"``, ``"preset"`` or ``"your own file"``
    :ivar at: ``(file, line)`` of what sets it, if a file does
    """

    key: str
    value: str
    doc: str = ""
    source: str = ""
    at: Optional[Tuple[str, int]] = None


def applied(arguments: tuple[str, ...], options: dict[str, str]) -> List[Applied]:
    """The settings a notebook's ``setup()`` left changed, with where
    each is from; for :mod:`kilojoule.editor`, which has just run it

    :param arguments: the call's positional arguments
    :param options: its keyword arguments
    """
    from .._params import _SECTIONS

    sources = _sources(arguments, options)
    result = []
    for key, value in params.changed().items():
        source, at = _source_of(key, sources)
        section = key.partition(".")[0]
        doc = params._parameters[key].doc if key in params._parameters else _SECTIONS[section].doc
        result.append(Applied(key, toml_text(value), doc, source, at))
    return result


def options(arguments: tuple[str, ...], given: dict[str, Any]) -> List[dict]:
    """The settings an editor offers to change, in groups, each with its
    value now, where that's from, and the values to pick from; for
    :mod:`kilojoule.editor`

    :param arguments: the positional arguments of the notebook's ``setup()``
    :param given: its keyword arguments
    :returns: the groups, each a dict with its ``options``. In one of
        them ``written`` says ``setup()`` itself gives the setting, and
        ``waiting`` is the value it gives, in words, if that isn't the
        value now: the cell has changed since it ran
    """
    from ._options import GROUPS

    sources = _sources(arguments, given)

    def about(option):
        value = params[option.key]
        source, at = _source_of(option.key, sources)
        section, _, name = option.key.partition(".")
        own = given.get(section) or {}
        waiting = None
        if name in own:
            try:
                wanted = params._parameters[option.key].check(own[name])
                waiting = option.text(wanted) if wanted != value else None
            except ParameterError:  # setup() stops at it, and says so
                pass
        return {"key": option.key, "label": option.label, "doc": params._parameters[option.key].doc,
                "value": value, "text": option.text(value), "source": source,
                "at": {"file": at[0], "line": at[1]} if at else None, "written": name in own, "waiting": waiting,
                "default": option.text(params._default(option.key)),
                "choices": [{"value": c.value, "label": c.label, "detail": c.detail} for c in option.choices]}

    return [{"id": id, "label": label, "options": [about(option) for option in of]} for id, label, of in GROUPS]


def _sources(arguments, options):
    """What gives a notebook its settings, the one that counts first:
    ``(name, keys, file, above)``, the file and the table there it's in,
    if it's a file"""
    from .. import _setup
    from .._params import _SECTIONS, user_config_file, user_display_settings

    def names(settings):
        """The keys of :meth:`Parameters.changed` that `settings` sets"""
        found = set()
        for key, value in settings.items():
            found.update(f"{key}.{k}" for k in value) if key in _SECTIONS and isinstance(value, dict) else found.add(key)
        return found

    given = {}
    for section in ("display", "styles", "solver", "optimize", "uncertainty", "devices"):
        given.update({f"{section}.{k}": v for k, v in (options.get(section) or {}).items()})
    for option, key in (("names", "names"), ("nomenclature", "nomenclature"), ("matplotlib", "matplotlib"),
                        ("aliases", "properties.aliases"),
                        ("convention", "properties.convention"), ("textbook", "formulas.textbooks"),
                        ("units", "units.system"), ("T", "units.T")):
        if options.get(option) is not None:
            given[key] = options[option]
    sources = [("setup()", names(given), None, ())]
    name, chosen = options.get("profile"), arguments[0] if arguments else options.get("preset")
    if name:
        try:
            preset, system, T, settings, file = _setup._profile_settings(name, options.get("config"))
        except ParameterError:
            pass
        else:
            chosen = chosen or preset
            units = {k: v for k, v in (("units.system", system), ("units.T", T)) if v}
            sources.append(("profile", names({**settings, **units}), file, ("profiles", name)))
    if chosen in _setup.PRESETS:
        sources.append(("preset", names({**_setup.PRESETS[chosen].settings, "units.system": 1, "units.T": 1}), None, ()))
    try:  # a course's nomenclature, the nearest file first
        from .. import nomenclature

        for entries, file in reversed(nomenclature.from_files(config=options.get("config"))):
            sources.append(("the course's file", names({"nomenclature": entries}), file, ()))
    except ParameterError:
        pass
    own = user_config_file()
    if own is not None:
        try:
            sources.append(("your own file", names(user_display_settings(own)), own, ()))
        except ParameterError:
            pass
    return sources


def _source_of(key, sources):
    """Which of `sources` gives a setting its value, and ``(file, line)``
    if it's in a file; ``("", None)`` if none does"""
    # what calculations show is set in letters (display.show) or in words (display.uncertainty)
    spellings = (key, *_show_keys()) if key == "display.show" else (key, "display.show") if key in _show_keys() else (key,)
    for source, keys, file, above in sources:
        for spelling in spellings:
            if spelling in keys:
                return source, _line_of(file, above, spelling) if file else None
    return "", None


#: a profile's own names for what are settings elsewhere
_IN_PROFILE = {"properties.aliases": ("aliases",), "properties.convention": ("convention",),
               "formulas.textbooks": ("textbook",)}


def _line_of(file, above, key):
    """``(file, line)`` of a setting in a file"""
    text = Path(file).read_text(encoding="utf-8")
    entries = _toml.read(text)
    section, _, item = key.partition(".")
    for path in ((*above, *_IN_PROFILE.get(key, ())), (*above, section, item)):
        if len(path) > len(above) and any(e.path == path for e in entries):
            break
    entry = _toml.find(entries, path)
    return str(file), _Lines(text).place(entry.key[0])[0] if entry else 0


# ------------------------------------------------------------ schemas


def schema(name: str = CONFIG_FILE, folder: str | Path | None = None) -> dict:
    """What a settings file can have in it, as a JSON Schema, for an
    editor that checks TOML with one

    :param name: ``"kilojoule.toml"``, ``"bank.toml"``, ``"problem.toml"`` or
        ``"grading.toml"``
    :param folder: where the file is, for what its course or its bank adds:
        a textbook, a facet (Default value = None)
    """
    from . import _schema as _settings_schema

    makers = {CONFIG_FILE: _settings_schema.settings_schema, "bank.toml": _settings_schema.bank_schema,
              "problem.toml": _settings_schema.problem_schema, "grading.toml": _settings_schema.grading_schema}
    if name not in makers:
        raise ValueError(f"there's no schema for {name!r}; there is for {', '.join(FILES)}")
    return makers[name](Path(folder).absolute() if folder else None)


def _capital(text):
    """A sentence's first letter, unless it's a name's (kSI, kiloJoule)"""
    return text if re.match(r"[a-z]+[A-Z.(]", text) else text[:1].upper() + text[1:]


def _types(node):
    found = node.get("type", ())
    return (found,) if isinstance(found, str) else tuple(found)


def _node(node, path):
    """The part of a schema that's about the key at `path`"""
    for key in path:
        if isinstance(key, int):
            node = node.get("items") or {}
        else:
            other = node.get("additionalProperties")
            node = node.get("properties", {}).get(key) or (other if isinstance(other, dict) else {})
    return node


def _values(node):
    """The values worth offering for a key, best first"""
    found = [*node.get("enum", ()), *node.get("examples", ())]
    if _types(node)[:1] == ("boolean",):
        found += [True, False]
    if "default" in node and not isinstance(node["default"], (dict, list)):
        found = [node["default"], *found]
    return list(dict.fromkeys(json.dumps(v, ensure_ascii=False) for v in found))


def _inside(text) -> str:
    """What goes between a TOML string's double quotes"""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _value_snippet(node):
    """A value to fill in, as a VS Code snippet"""
    from ..snippets._syntax import escape

    if "x-insert" in node:
        return node["x-insert"]
    types = _types(node)
    if types[:1] == ("array",):
        items = node.get("items") or {}
        return f"[{_value_snippet(items)}]" if items else "[$1]"
    choices = node.get("enum") or ([True, False] if types[:1] == ("boolean",) else None)
    if choices and len(choices) == 1:
        return toml_text(choices[0])
    if choices:
        texts = [_inside(c) if isinstance(c, str) else json.dumps(c) for c in choices]
        listed = "${1|" + ",".join(escape(t, ",|") for t in texts) + "|}"
        return f'"{listed}"' if isinstance(choices[0], str) else listed
    offered = [json.loads(v) for v in _values(node)]
    if node.get("default") and isinstance(node["default"], list):
        offered = [node["default"]]
    if offered and isinstance(offered[0], str):
        return f'"${{1:{escape(_inside(offered[0]))}}}"'
    if not offered and "string" in types:
        return '"$1"'
    if offered:
        return f"${{1:{escape(json.dumps(offered[0], ensure_ascii=False))}}}"
    return "{ $1 }" if "object" in types else "$1"


def _about(name, node, more="") -> str:
    """What a key is for, as Markdown"""
    parts = [f"**{name}**"]
    if node.get("description"):
        parts.append(_capital(node["description"]) + ".")
    facts = []
    if "default" in node:
        text = toml_text(node["default"])
        facts.append(f"Default: `{text}`" if len(text) <= 200 else "")
    if node.get("enum"):
        facts.append("One of " + ", ".join(f"`{toml_text(v)}`" for v in node["enum"]))
    limits = [f"{word} {node[k]}" for k, word in (("minimum", "from"), ("exclusiveMinimum", "greater than"),
                                                 ("maximum", "to"), ("exclusiveMaximum", "less than")) if k in node]
    if limits:
        facts.append("A number " + " ".join(limits))
    if any(facts):
        parts.append(". ".join(f for f in facts if f) + ".")
    if more:
        parts.append(more)
    return "\n\n".join(parts)


# ------------------------------------------------------------ at the cursor


def _known_file(path):
    path = Path(path).absolute()
    if path.name not in FILES:
        raise ValueError(f"{path.name} isn't a settings file kiloJoule knows")
    return path


def complete(path: str | Path, text: str, line: int, column: int) -> List[dict]:
    """What can go at the cursor in a settings file

    :param path: the file
    :param text: what it says now
    :param line: the cursor's line, from 0
    :param column: its column, from 0
    :returns: a dict for each: its ``label``, ``kind`` (``"table"``,
        ``"key"`` or ``"value"``), ``insert`` (a VS Code snippet) and
        ``text`` (the same without its stops), ``start`` and ``end`` of
        what it replaces, a ``detail`` and its ``doc`` in Markdown
    """
    path = _known_file(path)
    lines = _Lines(text)
    offset = lines.offset(line, column)
    place = _toml.at(text, offset)
    if place.kind == "none":
        return []
    root = schema(path.name, path.parent)
    entries = _toml.read(text)
    make = {"header": _headers, "key": _keys, "value": _offers}[place.kind]
    from ..snippets._syntax import text_of

    found = []
    for item in make(root, place, entries, text, offset, _own(path)):
        item["text"] = text_of(item["insert"])
        item["start"], item["end"] = lines.place(item["start"]), lines.place(item["end"])
        found.append(item)
    return found


def _tables(node, entries, own, above=(), deep=True):
    """The tables a file can have: ``(path, its schema, whether it's an
    array's)``. A part of a path that can be any name is ``None``, and one
    of these is given for each name the file has already. A setting that
    is itself a table, such as a style, is a key of its section and isn't
    listed"""
    for key, inside in node.get("properties", {}).items():
        if not above and inside.get("x-where") == "own" and not own:
            continue
        types, path = _types(inside), (*above, key)
        if "object" in types and "string" not in types:
            named = inside.get("additionalProperties")
            holds_tables = isinstance(named, dict) and _types(named)[:1] == ("object",)
            if not holds_tables and (deep or len(above) == 2):
                yield path, inside, False
            if deep:
                yield from _tables(inside, entries, own, path, deep=False)
            if holds_tables:
                yield (*path, None), named, False
                names = {e.path[len(path)] for e in entries if e.path[:len(path)] == path and len(e.path) > len(path)}
                for name in sorted(names):
                    yield (*path, name), named, False
                    yield from _tables(named, entries, own, (*path, name), deep=False)
        elif "array" in types and "object" in _types(inside.get("items") or {}):
            yield path, inside, True


def _headers(root, place, entries, text, offset, own):
    """``[…]``: the tables there can be"""
    from ..snippets._syntax import escape

    start = text.rfind("[", text.rfind("\n", 0, offset) + 1, offset) + 1
    rest = re.match(r"[^\]\n]*(\]*)", text[offset:])
    have = {e.path for e in entries if e.kind == "table"}
    for path, node, array in _tables(root, entries, own):
        if place.array and not array or (path in have and not array):
            continue
        insert = ".".join("${1:name}" if p is None else escape(toml_key(p)) for p in path)
        label = ".".join("<name>" if p is None else toml_key(p) for p in path)
        if array and not place.array:
            insert, label = f"[{insert}", f"[{label}"
        insert += "]" * max(0, (2 if array else 1) - len(rest[1]))
        yield {"label": label, "kind": "table", "insert": insert, "start": start,
               "end": offset + len(rest[0]) - len(rest[1]), "detail": node.get("description", ""),
               "doc": _about(f"[{label}]" if not label.startswith("[") else f"{label}]]", node)}


def _keys(root, place, entries, text, offset, own):
    """``… =``: what a table can set and doesn't yet"""
    from ..snippets._syntax import escape

    node = _node(root, place.path)
    word = re.match(r"[A-Za-z0-9_-]*\"?", text[offset:])[0]
    rest = text[offset + len(word):]
    has_value = re.match(r"[ \t]*=", rest)
    taken = {e.path for e in entries if not place.start <= e.key[0] <= offset}
    fresh = text[text.rfind("\n", 0, place.start) + 1:place.start].strip() == ""
    names = dict(node.get("properties", {}))
    other = node.get("additionalProperties")
    names.update({k: other if isinstance(other, dict) else {} for k in node.get("x-keys", ()) if k not in names})
    for name, inside in names.items():
        types = _types(inside)
        is_table = "object" in types and "string" not in types and not place.path
        if (*place.path, name) in taken or is_table or ("array" in types and "object" in _types(inside.get("items") or {})):
            continue
        key = toml_key(name)
        insert = escape(key) if has_value else f"{escape(key)} = {_value_snippet(inside)}"
        yield {"label": name, "kind": "key", "insert": insert, "start": place.start, "end": offset + len(word),
               "detail": inside.get("description", ""), "doc": _about(name, inside)}
    if fresh and not place.path and not place.quote:  # at the top of the file: a table can start here
        for item in _headers(root, _toml.Place("header"), entries, "[", 1, own):
            yield {**item, "label": f"[{item['label']}]" + ("]" if item["label"].startswith("[") else ""),
                   "insert": f"[{item['insert']}", "start": place.start, "end": offset + len(word)}


def _offers(root, place, entries, text, offset, own):
    """``= …``: a key's values"""
    from ..snippets._syntax import escape

    if len(place.quote) == 3 or "\n" in place.text:
        return
    node = _node(root, place.path)
    rest = re.match(r"[^\"'\n,\]}#]*", text[offset:])[0] if place.quote else re.match(r"[^\s,\]}#]*", text[offset:])[0]
    closed = text[offset + len(rest):].startswith(place.quote) if place.quote else True
    values = _values(node)
    default = json.dumps(node["default"], ensure_ascii=False) if "default" in node else ""
    if not values and not place.quote and not place.text and not isinstance(place.path[-1], int):
        snippet = _value_snippet(node)
        if snippet not in ("$1", '"$1"'):
            values = [None]
    for n, value in enumerate(values):
        if value is None:
            insert, label = snippet, "[…]" if snippet[0] == "[" else "{…}"
        elif place.quote:
            label = json.loads(value)
            if not isinstance(label, str):
                continue
            insert = escape(_inside(label) if place.quote == '"' else label) + ("" if closed else place.quote)
        else:
            insert, label = escape(value), value
        yield {"label": label, "kind": "value", "insert": insert, "start": place.start + len(place.quote),
               "end": offset + len(rest),
               "detail": "the default" if default and value == default else "",
               "doc": _about(".".join(str(p) for p in place.path if not isinstance(p, int)), node), "order": n}


def hover(path: str | Path, text: str, line: int, column: int) -> Optional[dict]:
    """What the key or table at the cursor is for: its ``text`` in
    Markdown, and its ``start`` and ``end``; ``None`` where there's
    nothing to say"""
    path = _known_file(path)
    lines = _Lines(text)
    offset = lines.offset(line, column)
    best = None
    for entry in _toml.read(text):
        for span in (entry.key, entry.value):
            if span and span[0] <= offset < span[1] and (best is None or span[1] - span[0] <= best[1][1] - best[1][0]):
                best = entry, span
    if best is None:
        return None
    entry, span = best
    keys = [p for p in entry.path if not isinstance(p, int)]
    node = _node(schema(path.name, path.parent), entry.path)
    if not node.get("description"):
        node = _node(schema(path.name, path.parent), keys)
    if not node.get("description"):
        return None
    name = ".".join(toml_key(k) for k in keys)
    return {"text": _about(f"[{name}]" if entry.kind == "table" else name, node),
            "start": lines.place(span[0]), "end": lines.place(span[1])}


# ------------------------------------------------------------ a new file

_OWN = """\
# My kiloJoule settings: how results look in every notebook on this computer.
# None of these changes a value. Take the # off a line to use it.
# What a course sets is in its own kilojoule.toml, which each notebook names.

[display]
# significant_figures = 4        # of values in %%kilojoule cells; "auto": each rounded where its uncertainty is
# table_significant_figures = 4  # of the tables of states
# symbolic = "steps"             # the equation: "hide", "line" (as written) or "steps" (with an integral's steps)
# numeric = "factors"            # the numbers substituted: "hide", "values" or "factors" (with conversion factors)
# uncertainty = "result"         # show uncertainties: "hide", or any of "terms,result,details"
# uncertainty_form = "relative"  # as a percentage: "absolute" or "relative"
# uncertainty_digits = 2         # digits an uncertainty is rounded to: 1 or 2
# error_bars = "cross"           # on plotted points: "leaning", "cross", "ellipse" or "hide"
# error_bar_style = { color = "match" }  # the points' own color; also linewidth, linestyle, alpha
# traceback = true               # errors with every call they came through, not only the notebook's lines

[styles]
# result = { color = "purple" }
# uncertainty = { color = "gray", size = "small" }

[names]
# mdot_air = "\\\\dot{m}_a"      # a variable's LaTeX

[matplotlib]
# "figure.dpi" = 120
"""

_COURSE = """\
# kiloJoule settings for the notebooks in this folder and the folders in it.

# A notebook uses a profile when it names it:
#     kj.setup("heat transfer", profile="course")
[profiles.course]
units = { system = "kSI", T = "degC" }
# textbook = "bergman7"          # formulas cite its equation numbers

# What calculations show.
# [profiles.course.display]
# significant_figures = 4        # "auto": each value rounded where its uncertainty is
# symbolic = "steps"             # the equation: "hide", "line" (as written) or "steps" (with an integral's steps)
# numeric = "factors"            # the numbers substituted: "hide", "values" or "factors" (with conversion factors)
# uncertainty = "result"         # where uncertainties are shown: "hide", or any of "terms,result,details"

# The solver, and the optimizer behind maximize() and minimize().
# [profiles.course.solver]
# enabled = true                 # solve every %%kilojoule cell's equations for its unknowns
# method = "auto"                # "symbolic", "numeric", or "auto": numeric only where there's no symbolic solution
# time_limit = 5                 # seconds to try for a symbolic solution
# steps_time_limit = 30          # seconds to work out the steps of a differential equation's solution
# [profiles.course.optimize]
# method = "auto"

# The compressors, pumps and turbines of kj.devices.
# [profiles.course.devices]
# incompressible = true          # a pump's liquid as incompressible: its isentropic work is v times the pressure rise

# Where uncertainty comes from. These change the uncertainties, not the values.
# [profiles.course.uncertainty]
# typed = "GUM"                  # a number typed with a decimal point: "GUM", "last digit", "half digit" or "exact"
# properties = true              # a property value has the uncertainty its source reports
# correlations = "separate"      # a correlation's own: "separate" (a ± of its own), "combined" or "off"
# track = true                   # false: every value is exact

# What homework is turned in as: "html", "pdf" (needs LaTeX) or "both".
# [homework]
# format = "pdf"
# crop = true                    # show only the parts of the hand work's pages with writing on them
# remove_background = true       # leave out the worksheet's grid, where it was written on as a PDF
# turn_in = "https://canvas.example.edu/courses/123/assignments"   # where it's turned in

# How walkthroughs look (kilojoule walkthrough --list-themes).
# [walkthrough]
# theme = "forest"               # one that comes with kiloJoule, or themes/NAME.css beside this file
# typing = false                 # what a step adds appears at once, and isn't typed out
"""


def template(own: bool = False) -> str:
    """The text of a new ``kilojoule.toml``, with its settings explained::

        from kilojoule import settings

        print(settings.template())           # a course's: a profile, with the usual settings
        print(settings.template(own=True))   # your own: how results look in every notebook

    :param own: ``True`` for your own settings file, ``False`` for a
        course's
    :returns: the text, to save as ``kilojoule.toml``
    """
    return _OWN if own else _COURSE


# ------------------------------------------------------------ the command line


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="kilojoule settings",
                                     description="The settings files that apply to a notebook, and what's wrong with them.")
    commands = parser.add_subparsers(dest="command")
    listing = commands.add_parser("files", help="the kilojoule.toml files for a folder's notebooks (the default)")
    listing.add_argument("folder", nargs="?", default=".", help="the folder (default: this one)")
    checking = commands.add_parser("check", help="check settings files")
    checking.add_argument("paths", nargs="*", metavar="PATH",
                          help="kilojoule.toml, bank.toml, problem.toml, grading.toml, course or assignment files, or a folder, for "
                               "the kilojoule.toml files that apply to it (default: this one)")
    making = commands.add_parser("schema", help="print a file's JSON Schema, for an editor that checks TOML with one")
    making.add_argument("name", nargs="?", default=CONFIG_FILE, choices=FILES)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.command == "schema":
        print(json.dumps(schema(args.name), indent=2))
        return 0
    if args.command == "check":
        return _check_command(args.paths or ["."])
    folder = Path(getattr(args, "folder", "."))
    if not folder.is_dir():
        print(f"There's no folder {str(folder)!r}", file=sys.stderr)
        return 1
    found = files(folder)
    print("Settings files for notebooks here, nearest first:" if found else "No settings files apply here.")
    for file in found:
        print(f"\n{file.path}" + ("  (your own)" if file.own else ""))
        for section in file.sections:
            print(f"  [{section.name}]  {section.text}" + ("" if section.applies else "  (not used here)"))
        for finding in file.findings:
            print(f"  ! {finding}")
    if not any(file.own for file in found):
        print(f"\nYour own would be {config_dir() / CONFIG_FILE}")
    return 0


def _check_command(paths):
    errors = 0
    for given in map(Path, paths):
        listed = [f.path for f in files(given)] if given.is_dir() else [given]
        if not listed:
            print(f"No settings files apply to {given.resolve()}")
        for path in listed:
            try:
                found = check(path)
            except ValueError as error:
                print(error, file=sys.stderr)
                errors += 1
                continue
            print(f"{path}: " + ("nothing wrong" if not found else f"{len(found)} to look at"))
            for finding in found:
                print(f"  {finding.severity}, {finding}")
            errors += any(f.severity == "error" for f in found)
    return 1 if errors else 0

