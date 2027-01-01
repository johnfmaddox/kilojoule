"""Reading a question file: Markdown in, :class:`Question` objects out

A question is a heading with its type in brackets, ``## 1. Title
[choice, 2 points]``, and everything below it to the next heading. What
only kiloJoule needs is in a comment after it, ``<!--[lines=4]-->``. The
answers are written in place: ticked boxes, ``{{ }}`` blanks, ``=>``
pairs, and a ``> [!answer]`` callout for what a person grades. See
docs/questions.md for the format.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ..rubric._frontmatter import front_matter_value, split_front_matter

#: the question types, and what each asks for
TYPES = {
    "choice": "multiple choice, one answer",
    "select": "select all that apply",
    "blank": "fill in the blank",
    "table": "fill in a table",
    "match": "matching",
    "short": "short response",
    "essay": "essay",
    "draw": "draw on a figure or plot",
}
#: the types scored from a rubric, in an answer callout
RUBRIC_TYPES = ("short", "essay", "draw")
#: options a heading's comment takes, and the types each is for
OPTIONS = {
    "id": tuple(TYPES),
    "credit": ("select", "blank", "table", "match"),
    "bank": ("blank", "table"),
    "extra": ("blank", "table"),
    "auto": ("short",),
    "lines": ("short", "essay", "draw"),
    "words": ("short", "essay"),
    "x": ("draw",), "y": ("draw",), "xlabel": ("draw",), "ylabel": ("draw",),
}
#: options that are a word alone
FLAGS = ("bank", "auto")

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
#: where a blank was, and where the choices or pairs were, in a question's text
BLANK, LIST = "\x00{}\x00", "\x01"

NUMBER = r"[-+]?(?:\d+(?:,\d{3})+(?:\.\d+)?|\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_FENCE = re.compile(r"^\s{0,3}(```+|~~~+)")
_MARKER = re.compile(r"<!--\s*\[([^\]]*)\]\s*-->")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
#: a heading's brackets: ``[choice, 2 points]``, ``[choice]`` or, with no type, ``[2 points]``; not a link's text
_TYPE = re.compile(r"\[\s*(?:([a-z]+)\s*(?:,\s*|(?=\])))?(?:(\d+(?:\.\d+)?)\s*(points?|pts?)?)?\s*\](?!\()", re.I)
_EXAMPLE = "## 1. Boundary layers [choice, 2 points]"
_LABEL = re.compile(r"^(?:(?:Question|Q)\s*([0-9]+[a-z]?)\b[.):]?|([0-9]+[a-z]?)[.):]|\(([0-9a-z]+)\))\s*", re.I)
_CHOICE = re.compile(r"^\s{0,3}[-*+]\s+\[([ xX])\]\s+(.*)$")
_PAIR = re.compile(r"^\s{0,3}[-*+]\s+(?:(.*?)\s+)?=>\s+(.*)$")
_CALLOUT = re.compile(r"^>\s*\[!(\w+)\][-+]?\s*(.*)$")
_RUBRIC = re.compile(r"^\s*[-*+]\s+\[\s*(\d+(?:\.\d+)?)\s*\]\s+(.*)$")
_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)>]+?)>?(?:\s+\"[^\"]*\")?\s*\)")
_OPTION = re.compile(r"""([\w-]+)(?:=(?:"([^"]*)"|(\S+)))?""")
_POINT = rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)"
_POINT_CHECK = re.compile(rf"^(through|above|below)\s+{_POINT}(?:\s*(?:\+-|±)\s*{_POINT})?$")
_SPAN_CHECK = re.compile(rf"^(rising|falling|level)\s+({NUMBER})\s*\.\.\s*({NUMBER})$")


class QuestionError(ValueError):
    """What's wrong with a question file, every problem with its line"""


@dataclass
class Key:
    """What a blank takes: ``text`` (any of ``accept``), ``number``, or
    ``pick`` (one of ``options``, by its letter or its words)"""

    kind: str
    accept: List[str] = field(default_factory=list)
    low: float = 0.0
    high: float = 0.0
    units: str = ""
    options: List[str] = field(default_factory=list)

    @property
    def shown(self) -> str:
        return "; ".join(self.accept)


@dataclass
class Item:
    """One thing a student answers. ``id`` is its column among the responses"""

    id: str
    key: Key
    prompt: str = ""


@dataclass
class Check:
    """What a drawn curve must do: ``through (0, 80) +- (0.05, 3)``"""

    kind: str
    at: Tuple[float, float]  # a point, or the two ends of a range of x
    tol: Optional[Tuple[float, float]] = None


@dataclass
class Credit:
    """One item of a rubric. ``phrases`` or ``checks`` say how to find it"""

    points: float
    text: str
    phrases: List[str] = field(default_factory=list)
    checks: List[Check] = field(default_factory=list)


@dataclass
class Question:
    label: str
    title: str
    type: str
    points: float
    text: str  # with BLANK and LIST where the answers go
    line: int
    level: int = 2
    options: Dict[str, Union[str, bool]] = field(default_factory=dict)
    choices: List[Tuple[str, bool]] = field(default_factory=list)
    items: List[Item] = field(default_factory=list)
    rubric: List[Credit] = field(default_factory=list)
    answer: str = ""
    feedback: str = ""

    @property
    def columns(self) -> List[str]:
        """The names of its columns among the responses"""
        return [item.id for item in self.items] or [self.label]

    @property
    def bank(self) -> List[str]:
        """The choices all its items share: a word bank, or matching's answers"""
        shared = self.type == "match" or self.options.get("bank")
        return self.items[0].key.options if shared and self.items else []

    def axis(self, name: str) -> Optional[Tuple[float, float]]:
        """The ends of a drawing's ``x`` or ``y`` axis"""
        value = self.options.get(name)
        return _range(value) if isinstance(value, str) else None


@dataclass
class QuestionSet:
    title: str
    parts: List[Union[str, Question]]  # text between questions, and questions
    path: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def questions(self) -> List[Question]:
        return [part for part in self.parts if isinstance(part, Question)]

    @property
    def points(self) -> float:
        return sum(question.points for question in self.questions)

    @property
    def columns(self) -> List[str]:
        return [column for question in self.questions for column in question.columns]


# ------------------------------------------------------------------ pieces


def split_list(text: str) -> List[str]:
    """``a; b; c``, with ``;`` inside ``$...$`` or quotes left alone"""
    parts = re.findall(r'(?:\$[^$]*\$|"[^"]*"|[^;])+', text)
    return [part.strip() for part in parts if part.strip()]


def _range(text: str) -> Optional[Tuple[float, float]]:
    match = re.fullmatch(rf"({NUMBER})\s*\.\.\s*({NUMBER})", text.strip())
    if not match:
        return None
    low, high = (number(end) for end in match.groups())
    return (low, high) if low < high else None


def number(text: str) -> float:
    return float(text.replace(",", ""))


def known_units(text: str) -> bool:
    from ..units import Quantity

    try:
        Quantity(1, text)
    except Exception:
        return False
    return True


def read_key(text: str) -> Key:
    """What's between ``{{`` and ``}}``. ValueError if it can't be an answer"""
    text = text.strip()
    if not text:
        raise ValueError("an empty blank: write its answer between {{ and }}")
    parts = split_list(text)
    if any(re.match(r"\[[ xX]\]", part) for part in parts):
        options, right = [], []
        for part in parts:
            match = re.match(r"\[([ xX])\]\s*(.*)", part)
            words = match[2] if match else part
            options.append(words)
            if match and match[1] in "xX":
                right.append(words)
        if len(right) != 1 or len(options) < 2:
            raise ValueError(f"{{{{{text}}}}} needs two or more choices, one of them ticked with [x]")
        return Key("pick", right, options=options)
    if len(parts) == 1:
        numeric = _number_key(text)
        if numeric:
            return numeric
    return Key("text", [part.strip('"') if part[0] == part[-1] == '"' else part for part in parts])


def _number_key(text: str) -> Optional[Key]:
    between = re.fullmatch(rf"({NUMBER})\s*\.\.\s*({NUMBER})(?:\s+(.+))?", text)
    if between:
        low, high = sorted((number(between[1]), number(between[2])))
        units = between[3] or ""
    else:
        match = re.fullmatch(
            rf"({NUMBER})(?:\s+([^±+]+?))?(?:\s*(?:\+-|±)\s*({NUMBER})\s*(%)?(?:\s+(.+))?)?", text)
        if not match:
            return None
        value, tol = number(match[1]), match[3]
        width = 0.01 * abs(value) if tol is None else number(tol)
        if match[4]:
            width *= abs(value) / 100
        low, high = value - width, value + width
        units = match[5] or match[2] or ""
    if units and not known_units(units):
        return None
    return Key("number", [text], low=low, high=high, units=units)


def _take_blanks(text: str, start: int) -> Tuple[str, List[str]]:
    """The text with each ``{{...}}`` outside math and code replaced by a
    numbered placeholder, and what each held"""
    out, found, at = [], [], 0
    skip = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|`[^`\n]*`|\{\{((?:\$[^$\n]*\$|\"[^\"\n]*\"|(?!\}\}).)*)\}\}", re.S)
    for match in skip.finditer(text):
        if match[1] is None:
            continue
        out += [text[at:match.start()], BLANK.format(start + len(found))]
        found.append(match[1])
        at = match.end()
    return "".join(out + [text[at:]]), found


def _read_check(text: str) -> Check:
    point = _POINT_CHECK.match(text)
    if point:
        tol = (number(point[4]), number(point[5])) if point[4] else None
        return Check(point[1], (number(point[2]), number(point[3])), tol)
    span = _SPAN_CHECK.match(text)
    if span:
        return Check(span[1], (number(span[2]), number(span[3])))
    raise ValueError(f"{{{{{text}}}}} isn't something a curve can be checked for: through, above or below "
                     "(x, y), or rising, falling or level a..b")


# ------------------------------------------------------------------ a file


def read_questions(source: Union[str, Path]) -> QuestionSet:
    """The questions in a Markdown file (a path), or in Markdown text

    Raises :class:`QuestionError`, listing everything wrong, if any
    question couldn't be asked or scored as it's written.

    To read a file and go through its questions::

        from kilojoule import questions
        quiz = questions.read_questions("Convection concepts.md")
        quiz.points     # 27.0, what all its questions are worth
        for question in quiz.questions:
            print(question.label, question.type, question.points)    # 1 choice 2.0, and so on

    :param source: the file's path, or its text
    """
    path = None
    if isinstance(source, Path) or "\n" not in source:
        path = Path(source)
        source = path.read_text(encoding="utf-8-sig")
    return _Reader(source.replace("\r\n", "\n"), path).read()


class _Reader:
    def __init__(self, text: str, path: Optional[Path]):
        front, body = split_front_matter(text)
        self.front, self.path = front, path
        self.offset = text.count("\n") - body.count("\n")
        # comments that aren't markers go now; their lines stay, for line numbers
        self.lines = _COMMENT.sub(
            lambda m: m[0] if _MARKER.fullmatch(m[0]) else "\n" * m[0].count("\n"), body).split("\n")
        self.errors: List[Tuple[int, str]] = []
        self.warnings: List[str] = []

    def error(self, line: int, message: str) -> None:
        self.errors.append((line, message))

    def read(self) -> QuestionSet:
        parts: List[Union[str, Question]] = []
        title = front_matter_value(self.front, "title") if self.front else None
        count = 0
        for line, head, body in self._sections():
            heading = _HEADING.match(head) if head else None
            marker = _MARKER.search(head) if heading else None
            brackets = self._brackets(head) if heading else None
            if brackets or marker:
                count += 1
                question = self._question(line, heading, brackets, marker, body, count)
                if question:
                    parts.append(question)
                continue
            text = "\n".join(([head] if head else []) + body)
            text = _MARKER.sub("", text).strip("\n")
            if any(_CHOICE.match(row) or _CALLOUT.match(row) and "answer" in row.lower() for row in body) \
                    or _take_blanks(text, 0)[1]:
                self.error(line, "has an answer in it, but no question type: add one to its heading, "
                                 f"as in {_EXAMPLE}")
            if heading and len(heading[1]) == 1 and not title:
                title = heading[2]
            if text.strip():
                parts.append(text)
        labels: Dict[str, int] = {}
        for question in parts:
            if isinstance(question, Question):
                if question.label in labels:
                    self.error(question.line, f"question {question.label} is there twice "
                                              f"(also at line {labels[question.label]})")
                labels.setdefault(question.label, question.line)
        if not labels and not self.errors:
            self.error(1, f"no questions: a question is a heading with its type, as in {_EXAMPLE}")
        if self.errors:
            name = f"{self.path.name}, " if self.path else ""
            raise QuestionError("\n".join(f"{name}line {line}: {message}" for line, message in sorted(self.errors)))
        return QuestionSet(title or (self.path.stem if self.path else "Questions"), parts, self.path, self.warnings)

    def _sections(self):
        """(line number, heading or "", lines below it) for each heading"""
        start, head, body, fence = self.offset + 1, "", [], None
        for index, row in enumerate(self.lines, self.offset + 1):
            mark = _FENCE.match(row)
            if mark and fence is None:
                fence = mark[1]
            elif mark and mark[1].startswith(fence):
                fence = None
            if fence is None and _HEADING.match(row):
                yield start, head, body
                start, head, body = index, row, []
            else:
                body.append(row)
        yield start, head, body

    @staticmethod
    def _brackets(head):
        """The heading's brackets that hold a type, if any do; or else
        those with a word and points, a type misspelled"""
        found = [match for match in _TYPE.finditer(_COMMENT.sub("", head)) if match[1]]
        return next((match for match in found if match[1].lower() in TYPES),
                    next((match for match in found if match[3]), None))

    def _question(self, line, heading, brackets, marker, body, count) -> Optional[Question]:
        kind = brackets[1].lower() if brackets else None
        options = self._options(line, kind, marker[1]) if marker else {}
        if kind not in TYPES:
            if options is not None:  # (or else it's said already)
                self.error(line, f"{f'{brackets[0]} names no' if brackets else 'there is no'} question type: write it in "
                                 f"the heading, as in {_EXAMPLE}. Types: {', '.join(TYPES)}")
            return None
        if options is None:
            return None
        title = _COMMENT.sub("", heading[2])
        title = title.replace(brackets[0], "", 1).strip()
        points = brackets[2]
        label = _LABEL.match(title)
        if label:
            title = title[label.end():].strip()
        name = str(options.get("id") or (next(filter(None, label.groups())) if label else count))
        if not re.fullmatch(r"[\w-]+", name):
            self.error(line, f"id={name} can have only letters, numbers, - and _")
        question = Question(name, title, kind, float(points) if points else 1.0, "", line, len(heading[1]), options)
        rest = self._callouts(question, body)
        getattr(self, f"_{'rubric' if kind in RUBRIC_TYPES else 'blank' if kind == 'table' else kind}")(question, rest)
        question.text = _MARKER.sub("", question.text).strip("\n")
        if kind in RUBRIC_TYPES and question.rubric:
            total = sum(credit.points for credit in question.rubric)
            if not points:
                question.points = total
            elif abs(total - question.points) > 1e-9:
                self.error(line, f"question {name} is worth {question.points:g}, but its rubric adds up to {total:g}")
        elif question.rubric:
            self.error(line, f"question {name}: a rubric is for {', '.join(RUBRIC_TYPES)} questions")
        if not question.text.replace(LIST, "").strip() and not title:
            self.error(line, f"question {name} asks nothing")
        if self.path:
            for image in _IMAGE.findall(question.text + question.answer):
                from urllib.parse import unquote
                if "://" not in image and not (self.path.parent / unquote(image)).is_file():
                    self.warnings.append(f"line {line}: question {name}'s figure {unquote(image)} isn't there")
        return question

    def _options(self, line, kind, text) -> Optional[dict]:
        """The options in the comment after a heading, ``lines=4``, for a
        question of type `kind`; ``None`` if one isn't known"""
        options = {}
        words = [(m[1], m[2] if m[2] is not None else m[3]) for m in _OPTION.finditer(text)]
        for name, value in words:
            if name in OPTIONS and (value is None) == (name in FLAGS):
                options[name] = True if value is None else value
            elif value is None and name in TYPES:
                self.error(line, f"<!--[{text}]-->: a question's type is written in its heading, where it can be seen: "
                                 f"[{name}, 2 points]")
                return None
            else:
                self.error(line, f"<!--[{text}]-->: {name if value is None else f'{name}={value}'} isn't known here. "
                                 f"Options: {', '.join(OPTIONS)}")
                return None
        for name in options:
            if kind in TYPES and kind not in OPTIONS[name]:
                self.error(line, f"{name} isn't for a {kind} question, only {', '.join(OPTIONS[name])}")
        if options.get("credit") not in (None, "all", "partial"):
            self.error(line, "credit is all or partial")
        for name in ("lines", "words"):
            if name in options and not str(options[name]).isdigit():
                self.error(line, f"{name} is a whole number")
        for name in ("x", "y"):
            if name in options and not _range(options[name]):
                self.error(line, f"{name}={options[name]} isn't a range such as {name}=0..10")
        if ("x" in options) != ("y" in options):
            self.error(line, "give both axes, x= and y=")
        return options

    def _callouts(self, question, body) -> List[str]:
        """The body without its answer and feedback callouts, which are read"""
        rest: List[str] = []
        current = None
        for row in body:
            start = _CALLOUT.match(row)
            if start:
                current = start[1].lower() if start[1].lower() in ("answer", "feedback") else None
                if current and start[2]:
                    self._callout_line(question, current, start[2])
                if current:
                    continue
            elif not row.startswith(">"):
                current = None
            if current:
                self._callout_line(question, current, re.sub(r"^> ?", "", row))
            else:
                rest.append(row)
        question.answer, question.feedback = question.answer.strip(), question.feedback.strip()
        return rest

    def _callout_line(self, question, name, text) -> None:
        item = _RUBRIC.match(text) if name == "answer" else None
        if not item:
            setattr(question, name, getattr(question, name) + text + "\n")
            return
        words, found = _take_blanks(item[2], 0)
        credit = Credit(float(item[1]), re.sub(r"\s*\x00\d+\x00", "", words).strip())
        for blank in found:
            for part in split_list(blank):
                if question.type == "draw":
                    try:
                        credit.checks.append(_read_check(part))
                    except ValueError as error:
                        self.error(question.line, f"question {question.label}: {error}")
                else:
                    credit.phrases.append(part.strip('"'))
        if credit.checks and not question.axis("x"):
            self.error(question.line, f"question {question.label}: a curve can be checked only on axes: "
                                      "add <!--[x=0..1 y=0..100]--> to its heading")
        question.rubric.append(credit)

    # ---------------------------------------------------------- the types

    def _list(self, question, body, pattern) -> List[re.Match]:
        """The lines that match, taken out of the question's text"""
        found, text = [], []
        for row in body:
            match = pattern.match(row)
            if match:
                if not found:
                    text.append(LIST)
                found.append(match)
            elif found and row.startswith("  ") and row.strip() and text[-1] == LIST:
                self.error(question.line, f"question {question.label}: keep each answer on one line ({row.strip()})")
            else:
                text.append(row)
        question.text = "\n".join(text)
        if self._stray(question.text):
            self.error(question.line, f"question {question.label}: {{{{ }}}} is for blank and table questions")
        return found

    @staticmethod
    def _stray(text) -> bool:
        return bool(_take_blanks(text, 0)[1])

    def _choice(self, question, body) -> None:
        question.choices = [(m[2].strip(), m[1] in "xX") for m in self._list(question, body, _CHOICE)]
        right = sum(ok for _, ok in question.choices)
        name = f"question {question.label}"
        if len(question.choices) < 2:
            self.error(question.line, f"{name} needs two or more choices, - [ ] or - [x]")
        elif question.type == "choice" and right != 1:
            self.error(question.line, f"{name} has {right} choices ticked. A choice question has one; "
                                      "use select for more")
        elif not right:
            self.error(question.line, f"{name} has no choice ticked. Offer \"none of these\" if none is right")
        if len(question.choices) > len(LETTERS):
            self.error(question.line, f"{name} has more than {len(LETTERS)} choices")
        self._repeated(question, [text for text, _ in question.choices])

    _select = _choice

    def _repeated(self, question, texts) -> None:
        for text in {text for text in texts if texts.count(text) > 1}:
            self.error(question.line, f"question {question.label} offers {text!r} twice")

    def _blank(self, question, body) -> None:
        text = "\n".join(body)
        if any(map(_CHOICE.match, body)):
            self.error(question.line, f"question {question.label}: - [ ] choices are for choice and select questions")
        question.text, found = _take_blanks(text, 0)
        if not found:
            self.error(question.line, f"question {question.label} has no blank: write each answer as {{{{answer}}}}")
        elif question.type == "table" and not re.search(r"^\s*\|.*\x00\d+\x00", question.text, re.M):
            self.error(question.line, f"question {question.label} has no table with a {{{{ }}}} cell")
        for index, blank in enumerate(found, 1):
            try:
                key = read_key(blank)
            except ValueError as error:
                self.error(question.line, f"question {question.label}: {error}")
                continue
            question.items.append(Item(question.label if len(found) == 1 else f"{question.label}.{index}", key))
        if question.options.get("bank"):
            right = [item.key.accept[0] for item in question.items]
            words = sorted({*right, *split_list(str(question.options.get("extra", "")))}, key=str.casefold)
            if len(words) > len(LETTERS):
                self.error(question.line, f"question {question.label}'s bank has more than {len(LETTERS)} words")
            for item, answer in zip(question.items, right):
                item.key = Key("pick", [answer], options=words)
        elif "extra" in question.options:
            self.error(question.line, f"question {question.label}: extra words are for a bank: add bank")

    def _match(self, question, body) -> None:
        pairs = [(m[1] or "", m[2].strip()) for m in self._list(question, body, _PAIR)]
        asked = [(left.strip(), right) for left, right in pairs if left.strip()]
        if len(asked) < 2:
            self.error(question.line, f"question {question.label} needs two or more pairs, - term => match")
        # in alphabetical order, so the order written doesn't give the answers
        rights = sorted({right for _, right in pairs}, key=str.casefold)
        if len(rights) > len(LETTERS):
            self.error(question.line, f"question {question.label} has more than {len(LETTERS)} matches")
        self._repeated(question, [left for left, _ in asked])
        question.items = [Item(f"{question.label}.{index}", Key("pick", [right], options=rights), left)
                          for index, (left, right) in enumerate(asked, 1)]

    def _rubric(self, question, body) -> None:
        question.text = "\n".join(body)
        name = f"question {question.label}"
        if self._stray(question.text) or any(map(_CHOICE.match, body)):
            self.error(question.line, f"{name} has an answer outside its > [!answer] callout")
        if not question.rubric:
            self.error(question.line, f"{name} has no rubric: in a > [!answer] callout, one line for each "
                                      "thing to look for, - [1] ...")
        if question.type == "draw" and not question.axis("x") and not _IMAGE.search(question.text):
            self.error(question.line, f"{name} has nothing to draw on: a figure, or axes (x=0..1 y=0..100)")
        if question.options.get("auto") and not all(credit.phrases for credit in question.rubric):
            self.error(question.line, f"{name}: auto needs phrases to look for, {{{{ }}}}, on every line of its rubric")
