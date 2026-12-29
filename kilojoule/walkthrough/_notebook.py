"""A walkthrough made from a notebook, whose markers say which step each part of it belongs to

:mod:`kilojoule.walkthrough._marks` reads the markers. Here the notebook
becomes a :class:`Lesson`, its cells are run as they are at each step, and
the page is made of what they show.

A step is made of stages: what's marked with the step itself
(``#[walkthrough=3]``), then what's marked with each of its substeps
(``#[walkthrough=3.1]``), in order. At a stage the notebook has the cells
and the lines of every stage up to it. While the page plays, a step's
stages come one after another; read any other way, the step is shown whole,
as its last stage has it.

- **What's shown**: the cells a step adds lines to, and any other whose
  output changes with them. The cells before are folded away. A step that
  adds no code keeps the cells of the step before it.
- **What's marked**: the lines the step adds and what they show, and what
  changed in the rest since the step before. Marks stay through a step's
  substeps: what came with an earlier one is marked still, and as *kept*, so
  the page draws attention only to what's new.
- **Running**: each stage's notebook is what it would be run from the top,
  in a kernel of its own. A stage whose cells are the first cells of a later
  one's isn't run again: its outputs are what the later one had by then. So
  a notebook that grows by whole cells is run once.
"""

from __future__ import annotations

import ast
import base64
import html
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote

from .. import _magic
from ..rubric import _markers
from . import _marks, _page
from ._marks import OFF, START
from ._page import WalkthroughError

#: a string's words in a cell of plain Python, as the kernel gives them back (`_PROBE`)
_SAID_RE = re.compile(r"<!--kilojoule-said\{(\d+)\}-->\n(.*?)\n<!--/kilojoule-said-->", re.S)
#: what's run before the notebook's cells: kiloJoule marks what each line shows, and `_kj_said` gives
#: the words of a string that has to be run
_PROBE = r'''
import kilojoule as _kj
from kilojoule.display import _calculations as _shown
_shown._line_marks = True


def _kj_said(_number, _value):
    import inspect
    from string.templatelib import Template
    from IPython.display import Markdown, display
    from kilojoule._showcalc.text import render

    _words = render(_value, globals()) if isinstance(_value, Template) else inspect.cleandoc(str(_value))
    display(Markdown(f"<!--kilojoule-said{{{_number}}}-->\n{_words}\n<!--/kilojoule-said-->"))


print(_kj.__file__)
print(_kj.__version__)
'''
#: cells that are for the instructor's files or a student's answers, and not part of a solution
_TOOL_RE = re.compile(r"\b(store_solutions?|check_solutions?|export_\w+|write_rubric|build_problem|build_assignment|"
                      r"write_answers)\s*\(")
#: what kj.setup() says it did: with the folder of a course's settings in it, it's for whoever runs the notebook
_SETUP_RE = re.compile(r"^kiloJoule set up for .*\n?", re.M)
_ATTACHMENT_RE = re.compile(r"attachment:([^)\s\"'>#]+)")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_PART_HEADING_RE = re.compile(r"^part ")
#: a line of a title cell in italics, or several: who wrote it, for which course
_BYLINE_RE = re.compile(r"\s*([*_])(?!\1)(?:(?!\n[ \t]*\n).)+\1\s*", re.S)
#: words that end with a period and don't end a sentence
_SHORT_RE = re.compile(r"(?:\b(?:Figs?|Eqs?|Nos?|Dr|Mr|Ms|Mrs|Prof|vs|cf|approx|ca|Ex|Sec|Ch|Ref|[A-Z])|e\.g|i\.e)\.$")
#: what isn't cut in a caption: math, code, and a link
_WHOLE_RE = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$|\\\(.+?\\\)|`[^`]+`|!?\[[^\]]*\]\([^)]*\)", re.S)
#: a caption's longest, in characters, when there's a comma or a semicolon to cut it at
LONGEST = 170
#: words said in a second
PACE = 2.5


# ---------------------------------------------------------------- the notebook, read


@dataclass
class Row:
    """A line of a cell's code

    :ivar place: the stage it comes with
    :ivar name: which line it is, the same at every stage: ``(the cell's number, its row)``
    :ivar live: the number of the text (:attr:`Lesson.texts`) it's part of,
        for one whose words only running it can tell. It's run, and not shown
    """

    text: str
    place: tuple
    name: tuple
    live: Optional[int] = None


@dataclass
class Cell:
    """A code cell

    :ivar number: which of the notebook's cells it is, from 1
    :ivar head: its ``%%`` line, or ``""``
    :ivar marked: whether it has any walkthrough's marker
    :ivar raises: whether it's tagged as one that may raise
    """

    number: int
    head: str
    rows: list
    marked: bool = False
    raises: bool = False

    @property
    def top(self) -> int:
        """The line of the cell its first row is on"""
        return 2 if self.head else 1

    def at(self, place: tuple, whole: bool) -> list:
        """Its rows at a stage, as they're run

        :param whole: whether it's its step's last stage. A text that has to be
            run is, from there on: it may say what a later substep calculates
        """
        def there(row):
            return row.place <= place and (row.live is None or row.place[0] < place[0] or whole)

        return _without_gaps([row for row in self.rows if there(row)])


def _without_gaps(rows: list) -> list:
    """Rows without blank ones at either end, or two together: what isn't there yet leaves no hole. Nothing if
    they're all blank"""
    out = []
    for row in rows:
        if row.text.strip() or (out and out[-1].text.strip()):
            out.append(row)
    while out and not out[-1].text.strip():
        out.pop()
    return out


@dataclass
class Words:
    """Text that belongs to a step

    :ivar words: it, as Markdown; ``None`` until it has been run
    :ivar cell: the number of the cell it's from, for a picture attached there
    :ivar source: how one that has to be run is written
    """

    place: tuple
    script: bool
    words: Optional[str]
    cell: int
    source: str = ""


@dataclass
class Stage:
    """A step's part: what comes with the step itself, or with one of its substeps

    :ivar label: ``"3.1"`` or ``"3.b"``; ``""`` for the step's own
    :ivar text: what's shown of its text, as Markdown
    :ivar script: what's said, as Markdown
    :ivar picture: what's shown beside the cells from this stage on: ``(what it is, its file, the percent of its
        height)``
    """

    place: tuple
    label: str = ""
    text: str = ""
    script: str = ""
    picture: tuple = ()

    @property
    def cues(self) -> list:
        """What's said, a caption at a time: ``[(Markdown, seconds)]``"""
        return [cue for paragraph in paragraphs(self.script) for cue in paragraph]

    @property
    def seconds(self) -> int:
        """How long it's up while the page plays: long enough to say, or to read"""
        said = sum(seconds for _, seconds in self.cues)
        words = len(re.findall(r"\w+", self.text))
        read = min(max(2 + words / 4, 4 if self.place[1] else 5), 14)
        return round(max(said, read))


@dataclass
class Step:
    number: int  # as it's marked
    title: str
    stages: list

    @property
    def seconds(self) -> int:
        return sum(stage.seconds for stage in self.stages)


@dataclass
class Lesson:
    """A notebook as a walkthrough"""

    name: str
    title: str
    statement: str
    cells: list
    texts: list
    steps: list = field(default_factory=list)
    titles: dict = field(default_factory=dict)  # {step: its title, from a marker's words}
    names: dict = field(default_factory=dict)  # {place: how it's written}
    source: str = ""
    folder: str = ""
    attached: dict = field(default_factory=dict)  # {(cell's number, name): (kind, bytes)}
    theme: str = ""
    typing: bool = True


def read(path: str | Path, log: Callable[[str], None] = lambda note: None) -> Lesson:
    """The walkthrough a notebook's markers describe

    :param path: the notebook
    :param log: what's worth telling whoever builds it is given to
    :raises WalkthroughError: for a marker that can't be read, or no marker at all
    """
    path = Path(path)
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = nb["cells"]
    except (ValueError, KeyError) as error:
        raise WalkthroughError(f"{path.name} isn't a notebook: {error}") from None
    lesson = Lesson(path.stem, path.stem, "", [], [], folder=str(path.resolve().parent))
    sources = [_text(cell) for cell in cells]
    lesson.source = source_of(nb)
    stated, own = [], set()  # what's marked as the statement, and the Markdown cells with a marker
    skipped, title = [], None
    for number, (cell, source) in enumerate(zip(cells, sources), 1):
        kind = cell.get("cell_type")
        for name, data in (cell.get("attachments") or {}).items():
            for mime, content in data.items():
                lesson.attached[number, unquote(name)] = (mime, base64.b64decode(_joined(content)))
        if kind == "markdown":
            if title is None and (heading := _first_heading(source)):
                title = lesson.title = heading
            marks = _marks.read_markdown(source)
            _check(path, number, source, marks, _comments)
            if marks.marked:
                own.add(number - 1)
                stated += [Words(START, False, text.words, number) for text in marks.texts if text.place == START]
                _gather(lesson, marks, number, source)
        elif kind == "code" and source.strip():
            marks = _marks.read_code(source)
            _check(path, number, source, marks, _markers.find_comments)
            if not marks.marked and _TOOL_RE.search(source):
                skipped.append(number)
                continue
            lesson.cells.append(_cell(lesson, cell, source, marks, number))
    if skipped:
        log(f"cell{_s(skipped)} {_list(skipped)} left out: made to write or check answers, not a part of the solution")
    _number(lesson, path, log)
    lesson.statement = _statement(lesson, cells, sources, own, stated)
    first = next((n for n, cell in enumerate(lesson.cells) if cell.marked), None)
    after = [cell.number for cell in lesson.cells[first:] if not cell.marked] if first is not None else []
    if after:
        log(f"cell{_s(after)} {_list(after)} {'have' if after[1:] else 'has'} no marker, and so {'are' if after[1:] else 'is'} "
            "there from the beginning. `#[walkthrough=N]` on a cell's first line puts it in step N, and "
            "`#[walkthrough=off]` leaves it out")
    return lesson


def source_of(nb: dict) -> str:
    """What a notebook's page is made from: its cells, without their outputs"""
    return "\n\0\n".join(f"{cell.get('cell_type')}\n{_text(cell)}" for cell in nb.get("cells", []))


def _joined(content) -> str:
    return "".join(content) if isinstance(content, list) else content


def _text(cell: dict) -> str:
    return _joined(cell.get("source", "")).replace("\r\n", "\n")


def _s(numbers) -> str:
    return "s" if len(numbers) > 1 else ""


def _list(numbers) -> str:
    words = list(map(str, numbers))
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _comments(source: str) -> list:
    """The comments in Markdown, as `kilojoule.rubric._markers.find_comments` gives a code cell's"""
    from ..assignments._student import _markdown_visible

    return [(row + 1, text.strip(), False) for row, text in _markdown_visible(source)[1]]


def _check(path, number, source, marks, comments):
    """Stop at a marker that can't be read, which would otherwise be an ordinary comment"""
    problems = list(marks.problems)
    if "walkthrough=" in source or "script" in source:
        for row, text, _ in comments(source):
            if re.search(r"walkthrough=|\bscript\b", text.partition("]")[0]) and (why := _markers.marker_problem(text)):
                problems.append((row, why))
    if problems:
        raise WalkthroughError("\n".join(f"{path.name}, cell {number}, line {row}: {why}" for row, why in problems))


def _gather(lesson, marks, number, source):
    """Take a cell's titles, its text and how its steps are written"""
    for step, title in marks.titles.items():
        lesson.titles.setdefault(step, title)
    for place, name in marks.names.items():
        lesson.names.setdefault(place, name)
    lesson.texts += [Words(text.place, text.script, text.words, number, "" if text.words is not None else
                           "\n".join(source.split("\n")[text.rows[0] - 1:text.rows[1]]))
                     for text in marks.texts if text.place not in (START, OFF)]


def _cell(lesson, cell, source, marks, number) -> Cell:
    """A code cell, with its lines as the solution handed out has them"""
    from ..assignments._student import clean_rows

    already = len(lesson.texts)
    _gather(lesson, marks, number, source)
    lines, gone = _marks.unmarked(source, marks)
    first = next((n for n, line in enumerate(lines) if line.strip()), 0)
    head = lines[first].strip() if lines[first].lstrip().startswith("%%") else ""
    start = first + 1 if head else 0
    live = {}  # a row: the text it's part of
    kept = [text for text in marks.texts if text.place not in (START, OFF)]
    for index, text in enumerate(kept, already):
        if text.rows is None:
            continue
        for row in range(text.rows[0], text.rows[1] + 1):
            if text.words is None:
                live[row] = index
                gone.discard(row)  # what's said is run too, for its words
            else:
                gone.add(row)
    if live and not _magic.is_cell(source):
        _wrap(lines, {index: row for row, index in reversed(live.items())})
    rows = []
    for row, line in clean_rows("\n".join(lines[start:])):
        row += start
        if row not in gone:
            rows.append(Row(line, marks.places[row - 1], (number, row), live.get(row)))
    below = None
    for row in reversed(rows):  # a blank line comes with the code after it, whatever text was between them
        if row.live is None and row.text.strip():
            below = row.place
        elif row.live is None and below is not None:
            row.place = below
    tags = (cell.get("metadata") or {}).get("tags") or []
    return Cell(number, head, rows, marks.marked, "raises-exception" in tags)


def _wrap(lines, starts):
    """Put `_kj_said(...)` around each string that's run in a cell of plain Python: ``{its text's number: its first row}``"""
    plain = _markers.neutralize_magics("\n".join(lines))
    places = {node.lineno: node for node in ast.parse(plain).body if _marks.is_text(node)}
    for index, row in starts.items():
        node = places[row].value
        for at, column, more in ((node.end_lineno, node.end_col_offset, ")"),
                                 (node.lineno, node.col_offset, f"_kj_said({index}, ")):
            line = lines[at - 1].encode("utf-8")
            lines[at - 1] = (line[:column] + more.encode() + line[column:]).decode("utf-8")


def _number(lesson, path, log):
    """The steps there are, with their stages, in order"""
    places = {row.place for cell in lesson.cells for row in cell.rows if row.text.strip()}
    places |= {text.place for text in lesson.texts} | {(step, 0) for step in lesson.titles}
    places -= {START, OFF}
    if not places:
        raise WalkthroughError(
            f"{path.name}: nothing in it is marked with a walkthrough's step. #[walkthrough=1] at the end of a line of "
            "code, or on a line of its own above some, puts it in step 1; in a Markdown cell it's <!--[walkthrough=1]-->")
    asked = sorted({step for step, _ in places})
    if asked != list(range(1, len(asked) + 1)):
        log(f"its steps are marked {_list(asked)}, and numbered 1 to {len(asked)}")
    for number, step in enumerate(asked, 1):
        written = {place: lesson.names[place].partition(".")[2] for place in sorted(places)
                   if place[0] == step and place[1]}
        if len({name.isdigit() for name in written.values()}) > 1:
            raise WalkthroughError(f"{path.name}: step {step} has substeps with numbers and with letters "
                                   f"({', '.join(f'{step}.{name}' for name in written.values())}); it can have either")
        subs = list(written)
        stages = [] if subs and (step, 0) not in places else [Stage((step, 0))]
        stages += [Stage(place, f"{number}.{n if written[place].isdigit() else chr(96 + n)}")
                   for n, place in enumerate(subs, 1)]
        lesson.steps.append(Step(step, "", stages))


def _statement(lesson, cells, sources, own, stated) -> str:
    """The problem's statement: the Markdown marked ``walkthrough=0``, or else the cells a student gets of it"""
    from ..assignments._student import _clean_markdown, statement_cells

    parts = []
    if stated:
        for words in stated:
            text, heading = words.words, _first_heading(words.words)
            if heading == lesson.title:
                text = _after_heading(text)
            parts.append(_attached(lesson, _plain_headings(text), words.cell))
    else:
        for index, reason in statement_cells(cells).items():
            if index in own:
                continue
            text = _clean_markdown(sources[index])
            body = _after_heading(text)
            if reason == "title":
                text = "" if _BYLINE_RE.fullmatch(body) else body
            elif not body.strip() and (_PART_HEADING_RE.match(reason) or reason.startswith(("Given", "Find"))):
                continue  # a heading over the solution of a part
            elif re.match(r"problem statement\b", _first_heading(text) or "", re.I):
                text = body
            parts.append(_attached(lesson, _plain_headings(text), index + 1))
    return "\n\n".join(part.strip("\n") for part in parts if part.strip())


def _outside_fences(text: str):
    """A text's lines, each with whether it's in a code block"""
    fenced = False
    for line in text.split("\n"):
        fence = line.lstrip().startswith(("```", "~~~"))
        yield line, fenced or fence
        fenced ^= fence


def _first_heading(text: str) -> Optional[str]:
    """The heading a text starts with, or None"""
    line = next((line for line in _page_text(text).split("\n") if line.strip()), "")
    heading = _HEADING_RE.match(line)
    return heading.group(2) if heading else None


def _page_text(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def _after_heading(text: str) -> str:
    """A text without the heading it starts with"""
    lines = text.split("\n")
    first = next((n for n, line in enumerate(lines) if _page_text(line).strip()), None)
    if first is None or not _HEADING_RE.match(_page_text(lines[first])):
        return text
    return "\n".join(lines[first + 1:]).strip("\n")


def _plain_headings(text: str) -> str:
    """A text with its headings in bold: the page's headings are its title and its steps'"""
    def plain(line, fenced):
        heading = None if fenced else _HEADING_RE.match(line)
        return f"\n**{heading.group(2)}**\n" if heading else line

    return re.sub(r"\n{3,}", "\n\n", "\n".join(plain(*line) for line in _outside_fences(text))).strip("\n")


def _attached(lesson, text: str, cell: int) -> str:
    """A text with the pictures attached to its cell inside it"""
    def held(match):
        found = lesson.attached.get((cell, unquote(match.group(1))))
        if not found:
            raise WalkthroughError(f"{lesson.name}, cell {cell}: the picture {match.group(1)} isn't attached to it")
        return f"data:{found[0]};base64,{base64.b64encode(found[1]).decode('ascii')}"

    return _ATTACHMENT_RE.sub(held, text)


def finish(lesson: Lesson, log: Callable[[str], None] = lambda note: None) -> None:
    """Give each stage its text, once every text has its words, and each step its title"""
    for step in lesson.steps:
        for stage in step.stages:
            for words in lesson.texts:
                if words.place != stage.place or not (words.words or "").strip():
                    continue
                if words.script:
                    stage.script += ("\n\n" if stage.script else "") + words.words.strip("\n")
                    continue
                text = words.words
                pictures = _page.PICTURE.findall(text)
                if len(pictures) > 1:
                    raise WalkthroughError(f"{lesson.name}, step {stage.label or step.number}: {len(pictures)} pictures on "
                                           "lines of their own; it shows one beside its cells, and others go in its text")
                if pictures:
                    stage.picture = _picture(lesson, words.cell, *pictures[0])
                    text = _page.PICTURE.sub("", text)
                text = _attached(lesson, text, words.cell).strip("\n")
                stage.text += ("\n\n" if stage.text and text else "") + text
        first = step.stages[0]
        title = lesson.titles.get(step.number)
        if not title and not first.label and (title := _first_heading(first.text)):
            first.text = _after_heading(first.text)
        first.text = first.text if first.label else _plain_headings(first.text)
        if not title:
            log(f"step {step.number} has no title. The first line of its text can be one, as a heading (## Properties), "
                "or the words after a marker: #[walkthrough=" f"{step.number}] Properties")
        step.title = title or f"Step {lesson.steps.index(step) + 1}"


def _picture(lesson, cell, what, file, part) -> tuple:
    """A picture beside a step's cells, from the line that names it: ``page.png#to-40`` is its top 40%"""
    upto = re.fullmatch(r"to-(\d{1,3})", part) if part else None
    if part and not (upto and 1 <= int(upto.group(1)) <= 100):
        raise WalkthroughError(f"{lesson.name}, cell {cell}: '#{part}' after the picture; it's #to-N, the percent of "
                               "the picture's height to show, 1 to 100")
    file = unquote(file)
    # what's attached is named by its cell too: two cells can each have an image.png
    return what.strip(), f"{cell}:{file}" if file.startswith("attachment:") else file, int(upto.group(1)) if upto else 100


def pictures(lesson: Lesson) -> dict:
    """The pictures the steps show, each read once: ``{its file: (kind, bytes, width, height)}``"""
    found = {}
    for step in lesson.steps:
        for stage in step.stages:
            if not stage.picture or stage.picture[1] in found:
                continue
            file = stage.picture[1]
            cell, _, name = file.partition(":attachment:")
            if name:
                held = lesson.attached.get((int(cell), name))
                if not held:
                    raise WalkthroughError(f"{lesson.name}, cell {cell}: the picture {name} isn't attached to it")
                kind, data = held
            else:
                path = Path(lesson.folder) / file
                if not path.is_file():
                    raise WalkthroughError(f"{lesson.name}, step {step.number}: its picture, {file}, isn't at {path}")
                kind, data = _page.IMAGES[path.suffix[1:].lower()], path.read_bytes()
            found[file] = (kind, data, *_page.size(kind, data))
    return found


# ---------------------------------------------------------------- what's said, cut into captions


def paragraphs(script: str) -> list:
    """What's said with a stage, its paragraphs cut into captions: ``[[(Markdown, seconds)]]``

    A caption is a sentence, or a part of a long one."""
    found = []
    for block in re.split(r"\n[ \t]*\n+", script.strip()):
        # a heading or a list is said as its words
        lines = [re.sub(r"^\s*(?:#{1,6}|[-*+]|\d+[.)])\s+", "\0", line) for line in block.split("\n")]
        for part in "\n".join(lines).split("\0"):
            if part.strip():
                found.append([(cue, _saying(cue)) for cue in _cut(" ".join(part.split()))])
    return found


def _saying(words: str) -> float:
    """How long words take to say. A symbol in math is a word"""
    count = len(re.findall(r"\w+", re.sub(r"\\[A-Za-z]+|[{}]", " ", words)))
    return round(max(1.5, count / PACE), 1)


def _cut(text: str) -> list:
    """A paragraph as its sentences, a long one cut at its commas"""
    whole = []

    def hide(match):
        whole.append(match.group(0))
        return f"\1{len(whole) - 1}\2"

    def show(piece):
        return re.sub("\1(\\d+)\2", lambda match: whole[int(match.group(1))], piece)

    hidden, out, start = _WHOLE_RE.sub(hide, text), [], 0
    for gap in re.finditer(r"(?<=[.!?])[\"')\]*_]*\s+", hidden):
        if _SHORT_RE.search(hidden[start:gap.start()]):
            continue
        out.append(hidden[start:gap.end()].strip())
        start = gap.end()
    out.append(hidden[start:].strip())
    sentences = []
    for piece in filter(None, out):
        parts = [piece]
        while len(show(parts[-1])) > LONGEST:
            last = parts[-1]
            stops = [m.end() for m in re.finditer(r"[,;]\s", last) if 40 <= m.end() <= len(last) - 40]
            if not stops:
                break
            stop = min(stops, key=lambda at: abs(len(show(last[:at])) - LONGEST * 2 / 3))
            parts[-1:] = [last[:stop].strip(), last[stop:].strip()]
        sentences += parts
    # a few words alone go with what's next to them
    joined = []
    for piece in map(show, sentences):
        if joined and len(joined[-1]) < 25 and len(joined[-1]) + len(piece) < LONGEST:
            joined[-1] += " " + piece
        else:
            joined.append(piece)
    return joined


# ---------------------------------------------------------------- running it


@dataclass
class Shown:
    """A cell at a stage: its rows, and what it shows"""

    cell: Cell
    rows: list
    outputs: list

    @property
    def lines(self) -> list:
        """Its rows as `kilojoule.walkthrough._page.shown` takes them, each without a mark"""
        return [(row.text, False, row.name) for row in self.rows]

    def said(self) -> list:
        """What it shows, to be compared"""
        return [(piece.kind, piece.text) for piece in _page._parts(self.outputs, whole=True)]


def _source(cell: Cell, rows: list) -> str:
    return "\n".join(([cell.head] if cell.head else []) + [row.text for row in rows])


def states(lesson: Lesson) -> list:
    """The notebook at each stage of each step, before it's run: ``[[[(cell, its rows)]]]``"""
    def at(place, whole):
        there = [(cell, cell.at(place, whole)) for cell in lesson.cells]
        return [(cell, rows) for cell, rows in there if rows]

    return [[at(stage.place, stage is step.stages[-1]) for stage in step.stages] for step in lesson.steps]


def run(lesson: Lesson, log: Callable[[str], None] = lambda note: None) -> tuple:
    """Run the notebook at each stage, and give the texts that needed it their words

    :returns: ``(what each stage shows, [[[Shown]]], what the cells there from the beginning show, [Shown], how names
        are styled by role)``
    """
    from concurrent.futures import ThreadPoolExecutor

    grown = states(lesson)
    began = [(cell, rows) for cell in lesson.cells if (rows := cell.at(START, True))]
    everything = [state for step in grown for state in step] + [began]
    keys = [tuple(_source(cell, rows) for cell, rows in state) for state in everything]
    # a notebook that is the start of a longer one is run with it
    chosen = {}
    for key, state in sorted(zip(keys, everything), key=lambda pair: -len(pair[0])):
        if key and not any(other[:len(key)] == key for other in chosen):
            chosen[key] = state
    with ThreadPoolExecutor(max_workers=_page.WORKERS) as pool:
        ran = dict(zip(chosen, pool.map(lambda state: _execute(lesson, state), chosen.values())))

    noted, styles = set(), []

    def shows(key, state):
        nonlocal styles
        if not key:
            return []
        longer = next(other for other in chosen if other[:len(key)] == key)
        by_then, found, noise = ran[longer]
        styles = found or styles
        for number, words in noise:
            if (number, words) not in noted:
                noted.add((number, words))
                log(f"cell {number} warns: {words}")
        return [Shown(cell, rows, _without_texts(lesson, cell, rows, outputs))
                for (cell, rows), outputs in zip(state, by_then[len(key) - 1])]

    results = [shows(key, state) for key, state in zip(keys, everything)]
    given = iter(results)
    return [[next(given) for _ in step] for step in grown], results[-1], styles


def _execute(lesson, state) -> tuple:
    """Run cells in a kernel of their own

    :returns: ``(outputs, styles, noise)``: for each cell, every cell's outputs when it had run; how names are
        styled by role; and what was warned of, ``[(cell's number, words)]``
    """
    import tempfile

    import nbformat
    from nbclient.exceptions import CellTimeoutError, DeadKernelError

    sources = [_PROBE, *(_source(cell, rows) for cell, rows in state)]
    roles = _page.MISSING + _page.FOUND
    sources.append(f"import json as _json\nprint(_json.dumps({{_role: _kj.styles.apply(_role, 'KJNAME') for _role in {roles!r}}}))")
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source) for source in sources])
    by_then, noise = [], []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        client = _page.kernel(notebook, lesson.folder or folder, allow_errors=True)
        client.reset_execution_trackers()
        with client.setup_kernel():
            for index, made in enumerate(notebook.cells):
                cell = state[index - 1][0] if 0 < index <= len(state) else None
                try:
                    client.execute_cell(made, index)
                except (CellTimeoutError, DeadKernelError) as error:
                    raise WalkthroughError(f"{lesson.name}, cell {cell.number if cell else '(first)'}: {error}") from None
                failed = next((output for output in made.outputs if output.output_type == "error"), None)
                if failed is not None and not (cell and cell.raises):
                    raise WalkthroughError(_failed(lesson, cell, state, made.source, failed))
                if index == 0:
                    where, version = made.outputs[0].text.split("\n")[:2]
                    if Path(where).resolve().parent.parent != _page.HOME:
                        raise WalkthroughError(f"{lesson.name}: ran with the kiloJoule in {where}, not the one in {_page.HOME}")
                if cell:
                    by_then.append([_page.released(deepcopy(done.outputs), version) for done in notebook.cells[1:index + 1]])
                    said = "".join(o.text for o in made.outputs if o.output_type == "stream" and o.name == "stderr")
                    if said.strip():
                        noise.append((cell.number, said.strip()[:400]))
    return by_then, _page.name_styles(json.loads(notebook.cells[-1].outputs[-1].text)), noise


def _failed(lesson, cell, state, source, error) -> str:
    """What to say of a cell that doesn't run"""
    if cell is None:
        return f"{lesson.name}: kiloJoule doesn't start here: {error.ename}: {error.evalue}"
    last = max(row.place for _, rows in state for row in rows)
    step = next((n for n, step in enumerate(lesson.steps, 1) if step.number == last[0]), None)
    when = f"at step {step}" if step else "at the beginning"
    said = f"{lesson.name}, cell {cell.number}, {when}: {error.ename}: {error.evalue}\n\n{source}\n"
    if not cell.marked and step is not None:
        said += ("\nThe cell has no marker, so it's there from the beginning. If it needs something a later step adds, "
                 "#[walkthrough=N] on its first line puts it in step N, and #[walkthrough=off] leaves it out.")
    elif cell.marked and any(row.place == START and row.text.strip() for row in cell.rows):
        said += ("\nThe lines of the cell with no marker are there from the beginning. #[walkthrough=N] at the end of a line "
                 "puts it in step N; on a line of its own, it puts what's under it there.")
    return said


def _without_texts(lesson, cell, rows, outputs) -> list:
    """A cell's outputs without the texts that were run for their words, which :attr:`Lesson.texts` gets, or anything
    that isn't the notebook's reader's"""
    kept = []
    for output in outputs:
        if output.output_type == "stream":
            text = "" if output.name == "stderr" else _SETUP_RE.sub("", output.text)
            if text.strip():
                output = deepcopy(output)
                output.text = text
                kept.append(output)
            continue
        data = output.get("data", {})
        if "text/markdown" in data:
            def take(match):
                """A line's part of the output: a text's words go to the text"""
                at = int(match.group(1)) - cell.top
                index = rows[at].live if 0 <= at < len(rows) else None
                if index is None:
                    return match.group(0)
                lesson.texts[index].words = match.group(3).strip("\n")
                return ""

            def said(match):
                lesson.texts[int(match.group(1))].words = match.group(2)
                return ""

            text = _SAID_RE.sub(said, data["text/markdown"])
            if _magic.is_magic_line(cell.head):
                text = _page.LINE_MARK.sub(take, text)
            if not text.strip():
                continue
            if text != data["text/markdown"]:
                output = deepcopy(output)
                output.data["text/markdown"] = text
        elif not data or set(data) <= {"application/javascript", "text/plain"} and "text/plain" not in data:
            continue
        kept.append(output)
    return kept


# ---------------------------------------------------------------- the page


def page(lesson: Lesson, shows: list, began: list, styles: list, source_name: str, recordings: Optional[list] = None,
         held: Optional[dict] = None, look: Any = None) -> str:
    """The page: every step, each with its stages

    :param shows: what each stage shows, and `began`, `styles`: from :func:`run`
    :param recordings: each step's recording, as `kilojoule.walkthrough._page.voices` gives them
    :param held: what :func:`pictures` gives
    """
    look = look or _page.Look(lesson.theme, lesson.folder)
    render = _page.markdown(look)
    shown_pictures = _page.Pictures(held or {})
    total = len(lesson.steps)
    parts = [shown_pictures.rules()] if shown_pictures.order else []
    parts += [_page.header(lesson.title, render(lesson.statement), lesson.typing),
              _page.bar([step.title for step in lesson.steps])]
    before = {cell.cell.number: cell for cell in began}  # what each cell showed when the step before ended
    last = [cell.cell.number for cell in began]  # the cells it showed
    for number, (step, states) in enumerate(zip(lesson.steps, shows), 1):
        seen, works, picture = set(), [], ()
        for at, (stage, state) in enumerate(zip(step.stages, states)):
            picture = stage.picture or picture
            work, there = _work(step, stage, state, before, last, look, render, styles, seen,
                                shown_pictures.panel(stage.picture) if stage.picture else
                                shown_pictures.panel(picture) if picture else "")
            if work and (not works or work != works[-1][1]):
                works.append((at, work))
        last = there
        before = {cell.cell.number: cell for cell in states[-1]}
        views = "".join(
            f'<div class="kj-work{layout}"' + (f' data-stage="{at}"' if len(step.stages) > 1 else "")
            + (" hidden" if (at, (layout, work)) != works[-1] else "") + f">{work}</div>"
            for at, (layout, work) in works)
        more = f' data-times="{" ".join(str(stage.seconds) for stage in step.stages)}"' if len(step.stages) > 1 else ""
        recording = recordings[number - 1] if recordings else None
        parts.append(_page.section(number, total, lesson.title, step.title,
                                   _page.hear(recording) + _say(step, render), views, step.seconds, more))
    return _page.document(lesson.title, "\n".join(parts), source_name, _page.digest(lesson.source), look, lesson.folder)


def _inline(render, words: str) -> str:
    """Words as HTML, without the paragraph around them"""
    made = render(words).strip()
    alone = re.fullmatch(r"<p>(.*)</p>", made, re.S)
    return alone.group(1) if alone and "<p>" not in alone.group(1) else made


def _say(step: Step, render) -> str:
    """A step's text, the list its substeps make under it, and what's said"""
    out = "".join(render(stage.text) for stage in step.stages if not stage.label and stage.text)
    items = [f'<li data-stage="{at}"><span class="kj-sub">{stage.label}</span><div>{_inline(render, stage.text)}</div></li>'
             for at, stage in enumerate(step.stages) if stage.label and stage.text]
    if items:
        out += '<ol class="kj-subs">' + "".join(items) + "</ol>"
    notes = ""
    for at, stage in enumerate(step.stages):
        if not stage.script:
            continue
        label = f'<b class="kj-sub">{stage.label}</b> ' if stage.label else ""
        for paragraph in paragraphs(stage.script):
            said = " ".join(f'<span class="kj-cue" data-seconds="{seconds:g}">{_inline(render, cue)}</span>'
                            for cue, seconds in paragraph)
            notes += f'<p data-stage="{at}">{label}{said}</p>'
            label = ""
    if notes:
        out += f'<details class="kj-notes"><summary>Notes</summary>{notes}</details>'
    return out


def _work(step, stage, state, before, last, look, render, styles, seen, picture) -> tuple:
    """A stage's panels, as ``((their layout's class, their HTML), the numbers of the cells in them)``"""
    def new(row):
        """The class of a row the step adds: one from an earlier substep is kept"""
        if row.place[0] != step.number:
            return ""
        return "new" if row.place == stage.place else "new kept"

    def adds(cell):
        return any(new(row) and row.live is None and row.text.strip() for row in cell.rows)

    state = [cell for cell in state if any(row.live is None for row in cell.rows)]  # not one that is all text
    added = [cell for cell in state if adds(cell)]
    changed = [cell for cell in state if cell not in added
               and (cell.cell.number not in before or before[cell.cell.number].said() != cell.said())]
    there = [cell.cell.number for cell in state if cell in added or cell in changed]
    if not there:
        there = [cell.cell.number for cell in state if cell.cell.number in last]
        if picture and not any(cell.cell.marked for cell in state if cell.cell.number in there):
            there = []  # a sketch before any of the solution's code: it has the page

    def code(cell, label):
        """A cell's lines, as they're written in the solution"""
        rows = _without_gaps([row for row in cell.rows if row.live is None])
        marked = look.lines("\n".join(row.text for row in rows)) if rows else []
        head = [_page.row(look.lines(cell.cell.head)[0], "magic")] if cell.cell.head else []
        return f'<pre aria-label="{html.escape(label)}">' + "".join(
            head + [_page.row(line, new(row)) for row, line in zip(rows, marked)]) + "</pre>"

    here = [cell for cell in state if cell.cell.number in there]
    others = [cell for cell in state if cell not in here]
    if not here and not picture:
        return None, there
    shown, out = [], []
    for cell in here:
        shown.append(code(cell, f"Cell {cell.cell.number} at this step"))
        was = before.get(cell.cell.number)
        fresh = not was  # nothing of it was there before the step: all it shows is the step's
        lines = [(row.text, new(row), row.name) for row in cell.rows]
        given = _page.shown(cell.outputs, render, lines, (was.outputs, was.lines) if was else ([], []), styles or None,
                            top=cell.cell.top, seen=seen, fresh=fresh)
        if given.strip():
            out.append(given)
    folded = ""
    if others and here:
        count = sum(bool(cell.cell.head) + sum(row.live is None for row in cell.rows) for cell in others)
        first = min(there)
        said = "The cells before" if all(cell.cell.number < first for cell in others) else "The other cells"
        said = said.replace("cells", "cell") if len(others) == 1 else said
        folded = (f'<details class="kj-given"><summary>{said} ({count} lines)</summary>'
                  + "".join(code(cell, f"Cell {cell.cell.number}") for cell in others) + "</details>")
    layout, work = "", ""
    if here:
        body = shown[0] if len(shown) == 1 else f'<div class="kj-cells">{"".join(shown)}</div>'
        label = "The cell" if len(here) == 1 else "The cells"
        work = f'<div class="kj-code"><p class="kj-label">{label} so far</p>{folded}{body}</div>'
        if out:
            panel = "".join(f'<div class="kj-cell-out">{each}</div>' for each in out) if len(out) > 1 else out[0]
            shows = "kiloJoule shows" if any(_magic.is_magic_line(cell.cell.head) for cell in here) else "What it shows"
            work += (f'<div class="kj-out"><p class="kj-label">{shows}{_page.key(panel)}</p>'
                     f'<div class="kj-out-box">{panel}</div></div>')
        else:
            layout = " only-code"
    if picture:
        layout = (" with-pic" if out else " with-pic no-out") if here else " only-pic"
    return (layout, picture + work), there


# ---------------------------------------------------------------- building it


def build(source: Path, folder: Path, program: Optional[str] = None, gif: bool = False, pdf: bool = True,
          paper: str = "letter", log: Callable[[str], None] = print, theme: Optional[str] = None,
          name: Optional[str] = None) -> list:
    """Build a notebook's page and, when there's a browser for them, its GIF and its PDF; gives the files' paths

    :param folder: where they go
    :param program: the browser
    :param theme: the page's colors, in place of the course's
    :param name: the files' name, without its ending; the notebook's by default
    """
    source = Path(source)

    def note(words):
        log(f"{source.stem}: {words}")

    lesson = read(source, note)
    course = _page.course_look(source, note)
    lesson.typing = course.get("typing", True)
    look = _page.Look(course.get("theme", "") if theme is None else theme, lesson.folder, note)
    shows, began, styles = run(lesson, note)
    finish(lesson, note)
    for number, step in enumerate(lesson.steps, 1):
        more = len(step.stages) - (not step.stages[0].label)
        note(f"step {number} of {len(lesson.steps)}, {step.title}" + (f" ({more} substep{'s' if more > 1 else ''})" if more else ""))
    recordings, held = clips(lesson, source, note), pictures(lesson)
    _page.heavy(source.stem, recordings, held, log)
    frames = [(number, at if len(step.stages) > 1 else None, stage.seconds)
              for number, step in enumerate(lesson.steps, 1) for at, stage in enumerate(step.stages)]
    return _page.write(Path(folder) / f"{name or source.stem}.html",
                       page(lesson, shows, began, styles, _page.named(source), recordings, held, look),
                       frames, len(lesson.steps), program, gif, pdf, paper, log)


def clips_folder(source: str | Path) -> Path:
    """Where a notebook's recordings are: ``<notebook>-narration/`` beside it"""
    return Path(source).with_name(f"{Path(source).stem}-narration")


def clip_names(steps: list) -> list:
    """The name of each step's recording, from its title: ``"(a) Reynolds number"`` -> ``a-reynolds-number``"""
    found = []
    for step in steps:
        name = re.sub(r"[^a-z0-9]+", "-", re.sub(r"\\[A-Za-z]+", " ", step.title).lower().replace("'", ""))
        name = again = name.strip("-")[:48].strip("-") or "step"
        while again in found:
            again = f"{name}-{found.count(name) + sum(other.startswith(f'{name}-') for other in found) + 1}"
        found.append(again)
    return found


def clips(lesson: Lesson, source: str | Path, log: Callable[[str], None] = lambda note: None) -> list:
    """Each step's recording as ``(kind of sound, its bytes)``, or None: a sound file with the step's name (`clip_names`)"""
    folder = clips_folder(source)
    there = {path.stem: path for path in sorted(folder.glob("*")) if path.suffix[1:].lower() in _page.SOUNDS}
    found = [there.pop(name, None) for name in clip_names(lesson.steps)]
    if there:
        log(f"{folder.name}/ has recordings that no step has the title of: {', '.join(path.name for path in there.values())}")
    return [path and (_page.SOUNDS[path.suffix[1:].lower()], path.read_bytes()) for path in found]
