"""Checking a course file or an assignment file as it's written (roadmap
feature 24, step 5), for :func:`kilojoule.settings.check`

Both are Markdown with YAML front matter: a course file has ``contents:``
(:mod:`kilojoule.course._publish`), an assignment file ``problems:``
(:mod:`kilojoule.assignments._assignment`). Each is read by the code that
publishes or builds it, which says what it can't follow and where.
"""

from __future__ import annotations

import datetime as _dt
import difflib
import re
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

from ..settings._toml import Entry
from ..rubric._frontmatter import front_matter_value, split_front_matter

if TYPE_CHECKING:
    from ..settings import _Notes

#: an assignment file's keys
ASSIGNMENT_KEYS = ("title", "date", "author", "profile", "problems", "appendix", "extra", "copies", "codes", "checks",
                   "versions", "handouts")


def kind(text: str) -> str:
    """``"course"``, ``"assignment"`` or ``""`` for other Markdown"""
    front = split_front_matter(text)[0]
    if front_matter_value(front, "contents") is not None:
        return "course"
    return "assignment" if front_matter_value(front, "problems") is not None else ""


def entries(text: str) -> List[Entry]:
    """Where each key and list item of the front matter is, by its path:
    ``("contents", "Homework", 0, "release")``"""
    front, body = split_front_matter(text)
    start = len(text) - len(body) - len(front)
    start = text.index(front, text.index("\n") + 1) if front else start
    found: List[Entry] = []
    try:
        import yaml

        node = yaml.compose(front, Loader=yaml.SafeLoader)
    except Exception:  # no PyYAML, or not valid YAML: the keys at the start of a line
        for m in re.finditer(r"^([\w-]+)[ \t]*:[ \t]*(.*?)[ \t]*\r?$", front, re.M):
            found.append(Entry((m[1],), "key", (start + m.start(1), start + m.end(1)), (start + m.start(2), start + m.end(2))))
        return found

    def span(n):
        end = n.end_mark.index
        while end > n.start_mark.index and front[end - 1] in " \t\r\n":  # a block's end is the next key
            end -= 1
        return start + n.start_mark.index, start + end

    def walk(n, path):
        if isinstance(n, yaml.MappingNode):
            for key, value in n.value:
                here = (*path, _plain(yaml, key))
                found.append(Entry(here, "key", span(key), span(value)))
                walk(value, here)
        elif isinstance(n, yaml.SequenceNode):
            for k, item in enumerate(n.value):
                found.append(Entry((*path, k), "item", span(item), span(item)))
                walk(item, (*path, k))

    if node is not None:
        walk(node, ())
    return found


def _plain(yaml, node):
    """A key as :func:`yaml.safe_load` gives it: ``1`` is a number"""
    return yaml.SafeLoader("").construct_object(node) if isinstance(node, yaml.ScalarNode) else node.value


def _close(name, choices) -> str:
    found = difflib.get_close_matches(str(name), choices, n=1)
    return f" Did you mean {found[0]}?" if found else ""


def yaml_error(text: str) -> Optional[tuple]:
    """``(message, offset)`` of what keeps the front matter from being
    read, or ``None``"""
    try:
        import yaml
    except ImportError:
        return None
    front, _ = split_front_matter(text)
    try:
        yaml.safe_load(front)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        what = getattr(error, "problem", None) or str(error)
        return f"This isn't valid YAML: {what}", text.index(front, text.index("\n") + 1) + (mark.index if mark else 0)
    return None


def check_course(path: Path, text: str, note: _Notes) -> None:
    """Note what's wrong with a course file"""
    from ._publish import KEYS, CourseFileError, _yaml, read_course_file

    try:
        data = _yaml(split_front_matter(text)[0], path.name)
        course = read_course_file(path, text, note)
    except (CourseFileError, ImportError) as error:
        note(error)
        return
    for key in data:
        if key not in KEYS:
            note(f"Publishing doesn't read {key!r}.{_close(key, KEYS)}", key, part="key", severity="warning")
    places = {}
    for entry in course.entries:
        dated = isinstance(entry.solutions, _dt.date)
        if dated and entry.release is not None and entry.solutions < entry.release:
            note(f"The solutions' date, {entry.solutions}, is before the release, {entry.release}: they go out together "
                 "on the release date.", *entry.at, "solutions", severity="warning")
        place = (entry.folder, entry.title.lower())
        if place in places and entry.title != ".":
            note(f"{places[place]} goes to the same place, {entry.folder}/{entry.title}: give one of them a title:",
                 *entry.at, severity="warning")
        places[place] = entry.written


def check_assignment(path: Path, text: str, note: _Notes) -> None:
    """Note what's wrong with an assignment file"""
    from ..assignments import _assignment as made
    from ..assignments._dealt import _Banks, _entry_slots, plan_deal
    from ..rubric._answers import CHECKS
    from ..rubric._render import problem_entries

    front = split_front_matter(text)[0]

    def attempt(function, *arguments, at=()):
        try:
            return function(*arguments)
        except (ValueError, OSError, KeyError) as error:
            said = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
            said = said.removeprefix(f"{path.name}: ")
            note(said.removeprefix(f"{at[0]}: ") if at else said, *at)
            return None

    for entry in entries(text):
        if len(entry.path) == 1 and entry.path[0] not in ASSIGNMENT_KEYS and _close(entry.path[0], ASSIGNMENT_KEYS):
            note(f"kiloJoule doesn't read {entry.path[0]!r}.{_close(entry.path[0], ASSIGNMENT_KEYS)}", *entry.path, part="key",
                 severity="warning")
    copies = attempt(made._count, front, "copies", "copies", at=("copies",))
    attempt(made._extra, front, at=("extra",))
    attempt(made._codes, front, at=("codes",))
    attempt(made._yes, front, "handouts", False, at=("handouts",))
    checks = front_matter_value(front, "checks")
    if checks and str(checks).strip().lower() not in CHECKS:
        note(f"{checks!r} isn't one of {', '.join(CHECKS)}", "checks")
    for n, name in enumerate(made._list(front_matter_value(front, "appendix"))):
        if not (path.parent / name).exists():
            listed = not isinstance(front_matter_value(front, "appendix"), str)
            note(f"{name} doesn't exist, so it won't be in the worksheet", "appendix", *([n] if listed else []),
                 severity="warning")

    listed = attempt(problem_entries, path, front, at=("problems",))
    banks, first, well = _Banks(path.parent), 1, True
    for n, item in enumerate(listed or ()):
        slots = attempt(_entry_slots, item, first, path, banks, at=("problems", n))
        well = well and slots is not None
        first += len(slots) if slots else 1
    if not listed or not well:
        return
    deal = attempt(plan_deal, path, copies or 0, None, front, at=("versions",) if front_matter_value(front, "versions") else
                   ("problems",))
    if deal is not None and deal.unique and not copies:
        note("A different exam for every student needs copies: too, or a roster when it's built", "versions", severity="warning")
    elif deal is not None and len(deal.letters) > 1 and not copies:
        note(f"This deals {len(deal.letters)} versions to numbered copies: give copies: too, or version: on a problem, "
             "for one version for everybody", "versions")
