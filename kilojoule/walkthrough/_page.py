"""A walkthrough's page, its GIF and its PDF, and the Markdown form of a walkthrough

A walkthrough written as a Markdown file also reads as a lesson:

- its ``# Title``, then the problem's statement;
- a ``python setup`` code block: the notebook's first cell, with the givens;
- a ``## Heading`` for each step, the text that goes with it, and
  ``python`` code blocks with the lines the step adds to the solving cell.
  A block says where its lines go after ``python``: ``top``, ``end`` (the
  default), ``above TEXT``, ``below TEXT`` or ``replace TEXT``, where TEXT
  is how the one line it means starts;
- for a step that is read aloud, ``![narration](clip.mp3)`` in the step: a
  recording of its text. The page's Play then plays each step's clip and
  moves on when it ends, with the step's text as the captions;
- a picture on a line of its own in a step, ``![Worked by hand](page.png)``,
  is shown beside the step's cell: hand work, or a view of a program.
  ``page.png#to-40`` shows the picture's top 40%, so one page of hand work
  can be uncovered a part at a time. A walkthrough whose steps have
  pictures and no code is a tour: a guide to an interface.

Its front matter can name a ``theme``: one of those that come with this
(:func:`themes`), or the colors in ``themes/NAME.css`` beside the file or
in a folder above it; the ``language`` its code is in,
when it isn't Python; and ``typing: off``. Code in another language isn't
run: what a step shows is written in the step, in an ``output`` block.

Each step's cell is run in a kernel of its own, as a notebook beside the
walkthrough's file, run from the top, would give it, and what kiloJoule
shows is kept. So a ``kilojoule.toml`` above the file applies to it. A step that raises or
warns stops the build. In what a step shows, the part that comes from the
lines the step adds is marked as those lines are, and what else is other
than it was a step earlier (a line that has its numbers now, a number that
changed, a name the solver found) is marked in a second way.

:mod:`kilojoule.walkthrough._notebook` reads the other form, a notebook
whose lines say which step they belong to, and makes the same page of it.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import html
import io
import os
import re
import subprocess
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union
from urllib.parse import unquote

#: what a note for whoever builds the page is given to
Log = Callable[[str], None]

#: where this kiloJoule is: the kernels that run a walkthrough's cells take theirs from here too
HOME = Path(__file__).resolve().parents[2]
PLAYER = Path(__file__).with_name("player.html")
#: Edge, Chrome or Chromium: any of them makes the GIF and the PDF. Chromium is last: it can be a build that was only
#: unpacked, not installed, and Ubuntu doesn't let one of those start
BROWSERS = [
    "msedge", "chrome", "google-chrome", "microsoft-edge", "chromium",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
#: a browser with nothing in it but the page. The first has Edge do the work in the process that was asked, not in one
#: it starts; others don't know it, and don't mind
PLAIN = ("--edge-skip-compat-layer-relaunch", "--disable-gpu", "--no-first-run", "--disable-extensions", "--disable-sync",
         "--disable-component-update", "--disable-background-networking")
#: how long a browser is given for a picture or a PDF (seconds): on a busy computer it can take a minute
LONGEST_WAIT = 300
#: how a browser's own folder is named, and the browsers that were started, each with its folder
PROFILE, _STARTED = "kj-browser-", []
#: MathJax with its fonts, compressed (tools/build_mathjax.py), and where a browser that can't unpack it gets it
MATHJAX = Path(__file__).with_name("_mathjax") / "mathjax.js.gz"
MATHJAX_SOURCE = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml-full.js"
#: what opens math in a page: a page with none carries no MathJax
MATH = re.compile(r"\\[(\[]|\\begin\{")

FENCE = re.compile(r"^```")  # a code block's first line, in whatever language, and its last
#: the first line of a callout: the quote's mark, its kind, its title
CALLOUT = re.compile(r"^(> ?)\[!(\w+)\][+-]?[ \t]*(.*)$", re.M)
#: the first line of a block whose lines the step adds: the walkthrough's language goes in it
CODE = r"^```+\s*{}(?![\w+-])[ \t]*(.*)$"
#: what marks a page whose examples the guide tool runs, writing each output under its code
#: (tools/build_guides.py), and the language such a page is taken to be in: one no code block is in
GUIDE = re.compile(r"<!--\s*kj:(?:output|setup)\b")
WRITTEN = "as written"
#: where a theme's and a language's files are: these folders, beside the walkthrough's file or above it
THEMES, LANGUAGES = "themes", "languages"
#: the themes that come with this. A course's own of the same name is used in place of one
COLORS = Path(__file__).with_name("_themes")
#: the theme that is kiloJoule's own look, by the names that mean it
DEFAULT_THEMES = ("", "default", "kilojoule")
#: the Pygments styles code is colored with, in a light panel and in a terminal's
SYNTAX, TERM_SYNTAX = "default", "github-dark"
#: what a theme's colors give when it doesn't say: tints of its two, in place of the default theme's
TINTS = """:root {
  --new: color-mix(in srgb, var(--mark) 17%, #fff); --new-flash: color-mix(in srgb, var(--mark) 45%, #fff);
  --changed: color-mix(in srgb, var(--accent) 15%, #fff); --changed-flash: color-mix(in srgb, var(--accent) 38%, #fff);
  --seen-dot: color-mix(in srgb, var(--accent) 32%, #fff);
}
#kj-app { border-top: 6px solid var(--accent); }
.print #kj-app { border-top: 0; }
.print .kj-where { border-bottom: 3px solid var(--accent); }
"""
#: a LaTeX environment, or \[ \], that is the whole of a paragraph
ALONE = re.compile(r"<p>(\\begin\{([a-z]+\*?)\}.*?\\end\{\2\}|\\\[.*?\\\])</p>", re.S)
PLACES = ("setup", "top", "end", "above", "below", "replace")
#: a still's width in the page's own pixels, and how many of the picture's go to one
STILL_WIDTH, STILL_TALLEST, SCALE = 960, 1200, 1.5
#: how many kernels, or browsers, work at once
WORKERS = 4
#: a step's recording: an image-style link to a sound file, on a line of its own or in the text
VOICE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+\.(mp3|m4a|ogg|oga|opus|wav))>?\s*\)", re.I)
SOUNDS = {"mp3": "audio/mpeg", "m4a": "audio/mp4", "ogg": "audio/ogg", "oga": "audio/ogg",
          "opus": "audio/ogg", "wav": "audio/wav"}
#: past this, a page's recordings are worth making smaller (bytes)
HEAVY = 2_000_000
#: a statement of more words than this can be folded away in the page
LONG = 80
#: a step's picture: an image on a line of its own, with how far down it's shown after a #
PICTURE = re.compile(
    r"^[ \t]*!\[([^\]]*)\]\(\s*<?([^)\s>#]+\.(?:png|jpe?g|gif|svg|webp))(?:#([^)\s>]*))?>?\s*\)[ \t]*$", re.I | re.M)
IMAGES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif",
          "svg": "image/svg+xml", "webp": "image/webp"}
#: the paper a PDF's pages can be, and what the page is asked for it with
PAPERS = {"letter": "?print", "a4": "?print=a4"}
#: what kiloJoule puts around a statement's part of a cell's output when it's asked to
#: (kilojoule.display._calculations._line_marks): the cell's lines the statement is on
LINE_MARK = re.compile(r"<!--kilojoule-line\{(\d+)(?:-(\d+))?\}-->(.*?)<!--/kilojoule-line-->", re.S)
#: the roles whose styles (kilojoule.styles) say a name has no value yet, and those that say where its value came
#: from: a name that gains or loses one says what it said, so a style alone isn't a change in a line
MISSING, FOUND = ("unknown", "design"), ("solved", "optimized", "known")
#: a number in an equation's TeX, with its power of ten; a length's (\mkern-1mu) isn't one
#: digits past the last certain one can be set back in a color: 4{\color{gray}{42.46}} is one number
NUMBER = re.compile(r"(?<![A-Za-z\\\d.^_])\d+(?:\.\d+)?(?![ \t]*(?:mu|em|ex|pt|px)\b)"
                    r"(?:\{\\color\{[^{}]+\}\{[\d.]+\}\})?"
                    r"(?:\s*\\times\s*10\^\{\s*-?\d+\s*\})?")
#: commands whose braces hold words, a length or a name, not math: a number in them isn't marked by itself
WORDS = re.compile(r"\\(?:text[a-z]*|mathrm|mbox|hbox|operatorname|hspace|label|tag|ref|eqref|class|cssId|style|color|"
                   r"bbox|rule)\b\*?\s*(?:\[[^\]]*\]\s*)?(?=\{)")
#: what a name's subscript opens with: the 2 in h_{2} says which one it is, and isn't a value
SUBSCRIPT = re.compile(r"(?<!\\)_\s*(?=\{)")
#: what an equation's row can start with that stays outside a mark, so its spacing is the row's
RELATION = re.compile(r"\s*(?:(?:=|<|>|\\(?:approx|neq|ne|leq|geq|le|ge|equiv|sim|simeq|propto|to|rightarrow|Rightarrow)"
                      r"(?![A-Za-z]))\s*)?")
#: what ends a row and isn't part of what it says
ROW_END = re.compile(r"\\(?:tag|label|notag|nonumber)(?![A-Za-z])")
#: a mark in an equation: MathJax gives what's in it this class
CHANGED = "\\class{kj-chg}{%s}"
#: an object's name where it has nothing to show: the last line of a cell that plots
ADDRESS = re.compile(r"\s*[\[(]?<[^<>]*\bat 0x[0-9A-Fa-f]+>.*", re.S)


class WalkthroughError(Exception):
    """Something in a walkthrough's file that can't be built; its message says where"""


@dataclass
class Step:
    title: str
    text: str = ""  # Markdown
    adds: list = field(default_factory=list)  # (place, anchor, code)
    voice: str = ""  # its recording, as the file names it (a path from the file's folder)
    picture: tuple = ()  # (what it is, its file as named, the percent of its height shown)
    output: str = ""  # what its code shows, for code that isn't run here


@dataclass
class Walkthrough:
    name: str
    title: str
    statement: str  # Markdown
    setup: str  # the first cell's code
    cell: str  # the solving cell's first line
    steps: list
    source: str  # the file's text
    # how its notebook styles a name by its role: (the TeX before the name, after it, whether the role is one of
    # MISSING). `run` reads them from the kernel; until then they're kiloJoule's defaults
    styles: list = field(default_factory=list)
    # the folder its cells run in, as a notebook's would: the walkthrough's own, so the kilojoule.toml files
    # above it apply (a course's profile) and a file a cell names is found. Without one, an empty folder
    folder: str = ""
    theme: str = ""  # its theme's name; "" is kiloJoule's own look
    language: str = "python"  # its code's. Only Python's is run
    typing: bool = True  # whether what a step adds is typed out while the page plays

    @property
    def runs(self) -> bool:
        return self.language in ("python", "py", "python3", "ipython")


def parse(text: str, name: str = "walkthrough", course: Optional[dict] = None) -> Walkthrough:
    """The walkthrough a file's text describes

    `course` is what the file has for its theme and its typing when its
    front matter doesn't say: what `course_look` gives."""
    lines = text.replace("\r\n", "\n").split("\n")
    settings = {key: value if isinstance(value, str) else "on" if value else "off" for key, value in (course or {}).items()}
    if lines and lines[0].strip() == "---":
        try:
            close = lines.index("---", 1)
        except ValueError:
            raise WalkthroughError(f"{name}: the front matter opened on line 1 has no closing ---") from None
        for line in lines[1:close]:
            key, colon, value = line.partition(":")
            if colon and key.strip() and not key.startswith((" ", "#")):
                settings[key.strip()] = value.strip().strip("\"'")
        lines = lines[close + 1:]
    language = settings.get("language", "python").lower()
    if GUIDE.search(text) and "language" not in settings:
        # a page whose examples are run where it's written (its outputs are in it): its code
        # blocks are part of its text, and nothing is run here
        language = WRITTEN
    opens = re.compile(CODE.format(re.escape(language)), re.I)
    typing = settings.get("typing", "on").lower()
    if typing not in ("on", "off", "yes", "no", "true", "false"):
        raise WalkthroughError(f"{name}: typing is {typing!r}; it can be on or off")

    title, statement, setup, steps = settings.get("title", ""), [], [], []
    here = statement  # where plain text goes: the statement, then each step's text
    number = 0
    while number < len(lines):
        line = lines[number]
        fence = opens.match(line)
        if fence:
            place, _, anchor = fence.group(1).strip().partition(" ")
            place = place or "end"
            if place not in PLACES:
                raise WalkthroughError(f"{name}: a code block is marked {place!r}; it can be "
                                       + ", ".join(PLACES[:-1]) + f" or {PLACES[-1]}")
            if (place in ("above", "below", "replace")) != bool(anchor.strip()):
                raise WalkthroughError(f"{name}: '{fence.group(1).strip()}' "
                                       + ("needs the start of the line it means" if not anchor.strip()
                                          else "takes nothing after it"))
            close = next((n for n in range(number + 1, len(lines)) if lines[n].startswith("```")), None)
            if close is None:
                raise WalkthroughError(f"{name}: the code block that opens with {line!r} isn't closed")
            code = "\n".join(lines[number + 1:close]).strip("\n")
            if place == "setup":
                setup.append(code)
            elif not steps:
                raise WalkthroughError(f"{name}: a code block comes before the first step's '## ' heading; "
                                       f"mark it '{language} setup' if it's the first cell")
            else:
                steps[-1].adds.append((place, anchor.strip(), code))
            number = close + 1
            continue
        if steps and language != "python" and re.match(r"^```+\s*output\s*$", line):
            close = next((n for n in range(number + 1, len(lines)) if lines[n].startswith("```")), None)
            if close is None:
                raise WalkthroughError(f"{name}: the output block in step {len(steps)} isn't closed")
            steps[-1].output += "\n".join(lines[number + 1:close]).rstrip() + "\n"
            number = close + 1
            continue
        if FENCE.match(line):
            # any other block is part of the text, a "## " in it too
            close = next((n for n in range(number + 1, len(lines)) if lines[n].startswith("```")), number)
            if here is not None:
                here += lines[number:close + 1]
            else:
                steps[-1].text += "\n".join(lines[number:close + 1]) + "\n"
            number = close + 1
            continue
        if line.startswith("## "):
            steps.append(Step(line[3:].strip()))
            here = None
        elif line.startswith("# ") and not steps:
            title = title or line[2:].strip()  # the front matter's title, if it has one, is the page's
        elif here is not None:
            here.append(line)
        else:
            steps[-1].text += line + "\n"
        number += 1
    if not title:
        raise WalkthroughError(f"{name}: no title; start with a '# Title' line")
    if not steps:
        raise WalkthroughError(f"{name}: no steps; each starts with a '## ' heading")
    if VOICE.search("\n".join(statement)):
        raise WalkthroughError(f"{name}: a recording comes before the first step; put it in the step it reads")
    for number, step in enumerate(steps, 1):
        clips = VOICE.findall(step.text)
        if len(clips) > 1:
            raise WalkthroughError(f"{name}, step {number} ({step.title}): {len(clips)} recordings; a step has one")
        if clips:
            step.voice = unquote(clips[0][0])
            step.text = VOICE.sub("", step.text)
        shown_here = PICTURE.findall(step.text)
        if len(shown_here) > 1:
            raise WalkthroughError(f"{name}, step {number} ({step.title}): {len(shown_here)} pictures on lines of "
                                   "their own; a step shows one beside its cell, and others go in its text")
        if shown_here:
            what, file, part = shown_here[0]
            upto = re.fullmatch(r"to-(\d{1,3})", part) if part else None
            if part and not (upto and 1 <= int(upto.group(1)) <= 100):
                raise WalkthroughError(f"{name}, step {number} ({step.title}): '#{part}' after the picture; "
                                       "it's #to-N, the percent of the picture's height to show, 1 to 100")
            step.picture = (what.strip(), unquote(file), int(upto.group(1)) if upto else 100)
            step.text = PICTURE.sub("", step.text)
        step.text = re.sub(r"\n{3,}", "\n\n", step.text).strip("\n")
    return Walkthrough(name, title, "\n".join(statement).strip("\n"), "\n\n".join(setup),
                       settings.get("cell", "%%kilojoule --solve" if language == "python" else ""), steps, text,
                       theme=settings.get("theme", ""), language=language, typing=typing in ("on", "yes", "true"))


def stages(walkthrough: Walkthrough) -> list:
    """The solving cell at each step: a list of its lines as (text, new in this step)"""
    return [[(text, new) for text, new, _ in cell] for cell in tracked(walkthrough)]


def tracked(walkthrough: Walkthrough) -> list:
    """The solving cell at each step, its lines as (text, new in this step, the line's number)

    A line keeps its number from the step that adds it on, wherever later
    steps move it to, so what it shows at one step can be set beside what
    it showed a step earlier. A line a step replaces is a new line."""
    return [cell for cell, _ in _grown(walkthrough)]


def _grown(walkthrough: Walkthrough) -> list:
    """What `tracked` gives, each step's with the lines it takes out: {the number of the line that takes a line's
    place: the line that was there}"""
    cell, found, count = [], [], 0
    for number, step in enumerate(walkthrough.steps, 1):
        cell, gone = [(text, False, name) for text, _, name in cell], {}
        for place, anchor, code in step.adds:
            new = [(text, True, count + n) for n, text in enumerate(code.split("\n"), 1)]
            count += len(new)
            if place == "top":
                cell[0:0] = new
            elif place == "end":
                cell.extend(new)
            else:
                at = [n for n, (text, _, _) in enumerate(cell) if text.strip().startswith(anchor)]
                if len(at) != 1:
                    raise WalkthroughError(
                        f"{walkthrough.name}, step {number} ({step.title}): '{place} {anchor}' means "
                        + ("no line of the cell" if not at else f"{len(at)} lines of the cell; give more of the line"))
                start = at[0] + (place == "below")
                if place == "replace":
                    # a line that takes the place of one from this same step takes over what that one replaced
                    text, new_too, name = cell[start]
                    old = gone.pop(name, None) if new_too else text
                    if old is not None:
                        gone[new[0][2]] = old
                cell[start:start + (place == "replace")] = new
        found.append((list(cell), gone))
    return found


def beside(folder: Union[str, Path, None], *names: str) -> Optional[Path]:
    """A file by the first of these names that is in the folder or in one above it, or None"""
    if folder:
        here = Path(folder).resolve()
        for place in (here, *here.parents):
            for name in names:
                if (place / name).is_file():
                    return place / name
    return None


def course_look(path: Union[str, Path], log: Log = lambda note: None) -> dict:
    """How a course's walkthroughs look: ``theme`` and ``typing`` in the ``[walkthrough]`` section of the nearest
    ``kilojoule.toml`` above a file that has each, as ``{"theme": "forest", "typing": False}``"""
    import tomllib

    from .._params import CONFIG_FILE

    found = {}
    for folder in Path(path).resolve().parents:
        try:
            said = tomllib.loads((folder / CONFIG_FILE).read_text(encoding="utf-8")).get("walkthrough", {})
        except OSError:
            continue
        except ValueError as error:
            raise WalkthroughError(f"{folder / CONFIG_FILE} can't be read: {error}") from None
        for key, kind in (("theme", str), ("typing", bool)):
            value = said.get(key) if isinstance(said, dict) else None
            if isinstance(value, kind):
                found.setdefault(key, value)
            elif value is not None:
                log(f"{folder / CONFIG_FILE}: [walkthrough] {key} is {value!r}, and isn't used: it's "
                    + ("a theme's name" if key == "theme" else "true or false"))
    return found


def themes() -> dict:
    """The themes that come with this: {name: what it looks like, from the comment its file starts with}"""
    return {file.stem: file.read_text(encoding="utf-8").split("*/")[0].removeprefix("/*").strip()
            for file in sorted(COLORS.glob("*.css"))}


def find_theme(name: str, folder: Union[str, Path, None] = None) -> Optional[Path]:
    """A theme's file: ``themes/NAME.css`` in the folder or one above it, or one of `themes`; None if there's neither"""
    file = beside(folder, f"{THEMES}/{name}.css") if re.fullmatch(r"[\w. -]+", name) else None
    if not file and name.lower() in themes():
        file = COLORS / f"{name.lower()}.css"
    return file


class Look:
    """How a page looks: its theme's colors, and its code colored by the language it's in

    :param theme: a theme's name: ``themes/NAME.css`` in `folder` or a folder
        above it, or one of `themes`. One that's neither is said to `log`,
        and the page has kiloJoule's own look
    :param log: what notes for whoever builds the page are given to. Nothing
        of them is in the page
    """

    def __init__(self, theme: str = "", folder: Union[str, Path, None] = None, log: Optional[Log] = None) -> None:
        from pygments.util import ClassNotFound

        self.folder, self.log = folder, log or (lambda note: None)
        self.lexers, self.colors = {}, ""
        self.theme = theme.strip()
        if self.theme.lower() not in DEFAULT_THEMES:
            file = find_theme(self.theme, folder)
            if file:
                self.colors = file.read_text(encoding="utf-8")
                if "</style" in self.colors.lower():
                    raise WalkthroughError(f"{file}: a theme is CSS alone; it can't have </style> in it")
            else:
                self.log(f"There's no theme {self.theme!r}: {THEMES}/{self.theme}.css isn't in {folder or 'a folder'} "
                         "or in one above it. The page has the default colors. "
                         f"The themes that come with this are {', '.join(themes())}.")
        self.themed = bool(self.colors)
        self.formats = {}
        for name, start in (("syntax", SYNTAX), ("term-syntax", TERM_SYNTAX)):
            asked = re.search(rf"--{name}\s*:\s*([\w-]+)", re.sub(r"/\*.*?\*/", "", self.colors, flags=re.S))
            try:
                self.formats[name] = self._formatter(asked.group(1) if asked else start)
            except ClassNotFound:
                self.log(f"Theme {self.theme!r}: Pygments has no style {asked.group(1)!r} for --{name}. "
                         f"The code has {start!r}.")
                self.formats[name] = self._formatter(start)

    @staticmethod
    def _formatter(style):
        from pygments.formatters import HtmlFormatter

        return HtmlFormatter(nowrap=True, style=style)

    def lexer(self, language: str) -> Any:
        """What colors a language's code: a ``languages/NAME.py`` with a ``CustomLexer`` in it, beside the
        walkthrough's file or above it, or else Pygments' own of that name. Plain text when there's neither"""
        from pygments.lexers import get_lexer_by_name, load_lexer_from_file
        from pygments.util import ClassNotFound

        language = language.lower()
        if language not in self.lexers:
            options = {"stripnl": False}
            own = beside(self.folder, f"{LANGUAGES}/{language}.py") if re.fullmatch(r"[\w+-]+", language) else None
            try:
                self.lexers[language] = (load_lexer_from_file(str(own), **options) if own
                                         else get_lexer_by_name(language, **options))
            except ClassNotFound as error:
                self.log(f"{own}: {error}. Its code isn't colored." if own else
                         f"Pygments has no language {language!r}, and {LANGUAGES}/{language}.py isn't in "
                         f"{self.folder or 'a folder'} or in one above it. Its code isn't colored.")
                self.lexers[language] = get_lexer_by_name("text", **options)
        return self.lexers[language]

    def lines(self, code: str, language: str = "python") -> list:
        """Code as HTML, a line each. It's read whole, so a string or a comment of several lines is one"""
        from pygments import highlight

        marked = highlight(code, self.lexer(language), self.formats["syntax"]).split("\n")
        marked += [""] * (len(code.split("\n")) - len(marked))
        # a line too long for its panel wraps after an opening parenthesis, not inside a name
        return [re.sub(r'(<span class="p">\(</span>)', r"\1<wbr>", line) for line in marked[:len(code.split("\n"))]]

    def css(self) -> str:
        """The rules this look adds to the player's: the code's colors, then the theme"""
        rules = []
        for name, places in (("syntax", (".kj-code", ".kj-snippet")), ("term-syntax", (".kj-term",))):
            for place in places:
                # a terminal's rules come later and are as specific, so in its panel they win
                scope = f".kj-code {place}" if place == ".kj-term" else place
                rules += [rule for rule in self.formats[name].get_style_defs(scope).split("\n")
                          if rule.startswith(f"{scope} .") and not rule.startswith(f"{scope} .hll")]
        # after a theme's colors, only what follows from them and isn't its own to say
        return "\n".join(rules + ([TINTS, self.colors] if self.themed else []))


def row(marked: str, kind: str = "", typed: Optional[tuple] = None) -> str:
    """A line of code in its panel, from its HTML

    :param kind: ``"new"``, ``"new kept"`` for one that came with an
        earlier substep of the same step, ``"old"`` for one taken out,
        ``"magic"``, ``"gap"`` where lines are left out, or nothing
    :param typed: which of a new line's characters to type out, as
        `retyped` gives them; all of them without it
    """
    said = {"new": "added: ", "old": "removed: "}.get(kind.partition(" ")[0])
    return (f'<span class="ln{" " + kind if kind else ""}"' + (f' data-typed="{typed[0]} {typed[1]}"' if typed else "") + ">"
            + (f'<span class="vh">{said}</span>' if said else "") + f"{marked or ' '}</span>")


def retyped(old: str, new: str) -> tuple:
    """Where a line that takes another's place differs from it, as (first, last + 1) of its characters

    Lines with little in common are typed whole."""
    first = len(os.path.commonprefix([old, new]))
    last = len(os.path.commonprefix([old[first:][::-1], new[first:][::-1]]))
    start, end = first, len(new) - last
    if first + last < 0.3 * len(new) or start == end:
        return 0, len(new)
    return start, end


def bar(titles: list) -> str:
    """The bar of buttons over the steps with these titles"""
    dots = "".join(f'<button type="button" class="kj-dot" aria-label="Step {n}: {html.escape(title)}" '
                   f'title="{n}. {html.escape(title)}"></button>' for n, title in enumerate(titles, 1))
    return ('<nav class="kj-bar" aria-label="Steps">'
            '<button type="button" class="kj-move" id="kj-back">\u25C0 Back</button>'
            f'<span id="kj-counter" aria-live="polite">Step 1 of {len(titles)}</span>'
            f'<span class="kj-dots">{dots}</span>'
            '<button type="button" class="kj-move" id="kj-play" aria-pressed="false">\u25B6 Play</button>'
            '<button type="button" class="kj-move" id="kj-next">Next \u25B6</button>'
            "</nav>")


def mathjax(app: str, carried: bool = True) -> str:
    """MathJax, for a page with this in it: the script and its fonts, about 0.9 MB, or nothing if it has no math

    :param carried: put MathJax in the page, so its math shows with no connection. ``False`` leaves it out
        and has the page fetch it: for pages on a site, many of them, that a reader opens online
    """
    import base64

    if not MATH.search(app):
        return ""
    if not carried:
        return f'<script type="text/plain" id="kj-mathjax" data-source="{MATHJAX_SOURCE}"></script>'
    packed = base64.b64encode(MATHJAX.read_bytes()).decode("ascii")
    return f'<script type="text/plain" id="kj-mathjax" data-source="{MATHJAX_SOURCE}">{packed}</script>'


def document(title: str, app: str, source_name: str, digest: str, look: Look,
             folder: Union[str, Path, None] = None, carried: bool = True) -> str:
    """A page around what's in it: the player's styles and script, and a look's

    :param app: the page's HTML: its header, `bar`, and a section for each step
    :param digest: what says which source the page was built from
    :param folder: where pictures named in the page are, to be put inside it
    :param carried: as `mathjax` takes it
    """
    values = {"SOURCE": html.escape(source_name), "HASH": digest, "TITLE": html.escape(title),
              "PYGMENTS": look.css(), "MATHJAX": mathjax(app, carried),
              "APP": app if folder is None else inline(app, folder, title)}
    return re.sub(r"%%(\w+)%%", lambda match: values[match.group(1)], PLAYER.read_text(encoding="utf-8"))


def kernel(notebook: Any, folder: Union[str, Path], **options: Any) -> Any:
    """What runs a notebook's cells: a kernel of its own, in a folder, with the kiloJoule this is a part of"""
    import warnings

    from nbclient import NotebookClient

    # zmq on Windows: "Proactor event loop does not implement add_reader"
    warnings.filterwarnings("ignore", message="Proactor event loop", category=RuntimeWarning)
    os.environ["PYTHONPATH"] = str(HOME)
    return NotebookClient(notebook, kernel_name="python3", resources={"metadata": {"path": folder}},
                          extra_arguments=["--IPKernelApp.log_level=40"],  # its notes on transport aren't the builder's
                          **{"timeout": 600, **options})


def run(walkthrough: Walkthrough, cell: list) -> list:
    """What kiloJoule shows for one stage's cell: its outputs, from a kernel of its own"""
    import nbformat
    from nbclient.exceptions import CellExecutionError

    # kiloJoule says which line each part of what it shows is from (LINE_MARK)
    probe = ("import kilojoule as _kj\nfrom kilojoule.display import _calculations as _shown\n"
             "_shown._line_marks = True\nprint(_kj.__file__)\nprint(_kj.__version__)")
    source = walkthrough.cell + "\n" + "\n".join(text for text, _ in cell)
    # and, after the setup, how it styles a name by its role
    styled = ("import json as _json\nprint(_json.dumps({_role: _kj.styles.apply(_role, 'KJNAME') "
              f"for _role in {MISSING + FOUND!r}}}))")
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(c) for c in (probe, walkthrough.setup, source, styled)])
    with tempfile.TemporaryDirectory() as folder:
        try:
            kernel(notebook, walkthrough.folder or folder).execute()
        except CellExecutionError as error:
            raise WalkthroughError(f"{walkthrough.name}: this cell doesn't run:\n\n{source}\n\n"
                                   f"{str(error)[-600:]}") from None
    where, version = notebook.cells[0].outputs[0].text.split("\n")[:2]
    if Path(where).resolve().parent.parent != HOME:
        raise WalkthroughError(f"{walkthrough.name}: ran with the kiloJoule in {where}, not the one in {HOME}")
    for ran in notebook.cells[1:]:
        noise = "".join(o.get("text", "") for o in ran.outputs if o.output_type == "stream" and o.name == "stderr")
        if noise.strip():
            raise WalkthroughError(f"{walkthrough.name}: this cell warns:\n\n{ran.source}\n\n{noise.strip()[:600]}")
    import json

    walkthrough.styles = name_styles(json.loads(notebook.cells[3].outputs[0].text))
    return released(notebook.cells[2].outputs, version)


def released(outputs: list, version: str) -> list:
    """A cell's outputs with kiloJoule's version, as ``kj.Sources()`` gives it, the release's: a working copy's is longer"""
    citation = HOME / "CITATION.cff"
    if citation.is_file():
        release = re.search(r'^version: "?([^"\n]+)', citation.read_text(encoding="utf-8"), re.M).group(1)
        for output in outputs:
            for kind in ("text/markdown", "text/plain"):
                if kind in output.get("data", {}):
                    output.data[kind] = output.data[kind].replace(f"kiloJoule {version}", f"kiloJoule {release}")
    return outputs


def markdown(look: Optional[Look] = None) -> Callable[[str], str]:
    """Markdown to HTML, with its math left as TeX between MathJax's delimiters, and its code colored by `look`

    The renderer is the one nbconvert turns a notebook's Markdown cells into
    HTML with. kiloJoule requires nbconvert, so a walkthrough needs nothing
    that kiloJoule doesn't."""
    from nbconvert.filters.markdown_mistune import IPythonRenderer, MarkdownWithMath

    class Renderer(IPythonRenderer):
        # \( \) and \[ \] in place of nbconvert's dollar signs: the page's MathJax
        # then reads only those, and a "$" the text means as a dollar stays one
        def inline_math(self, body):
            return f"\\({self.escape_html(body)}\\)"

        def block_math(self, body):
            return f"\\[{self.escape_html(body)}\\]"

        def block_code(self, code, info=None):
            language = (info or "").strip().split(" ")[0]
            code = code.rstrip("\n")
            marked = (look or Look()).lines(code, language) if language else [html.escape(code)]
            return '<pre class="kj-snippet">' + "\n".join(marked) + "</pre>\n"

    convert = MarkdownWithMath(renderer=Renderer(escape=False, exclude_anchor_links=True))

    def render(text):
        # a callout (> [!note] Title) is a quote headed by its title, or by what kind it is
        text = CALLOUT.sub(lambda m: f"{m.group(1)}**{m.group(3).strip() or m.group(2).capitalize()}**", text)
        # an environment that stands alone comes back as a paragraph: it's an equation, not a line of text
        return ALONE.sub(r'<div class="kj-math">\1</div>', convert.render(text))

    return render


@dataclass
class Piece:
    """A part of what a cell shows: an equation, a paragraph, a list's item, or something else (a table, a picture)"""
    kind: str  # "math", "item", "text" or "other"
    text: str  # its Markdown; an output that isn't Markdown is here as HTML
    first: int = 0  # the cell's lines its statement is on, the cell's first line being line 1; 0: no statement's
    last: int = 0
    mark: str = ""  # "new": from a line this step adds; "changed": other than it was a step earlier
    rows: list = field(default_factory=list)  # an equation's rows: None, "row", or which of the row's numbers changed
    ready: bool = False  # its text is HTML already
    kept: bool = False  # it was marked, and the same, a substep earlier


def _closes(text: str, start: int) -> int:
    """Where the brace group that opens at ``text[start]`` ends: the index after its ``}``"""
    depth, at = 0, start
    while at < len(text):
        if text[at] == "\\":
            at += 2  # a command's first character, or an escaped brace
            continue
        depth += (text[at] == "{") - (text[at] == "}")
        at += 1
        if depth == 0:
            return at
    return len(text)


def name_styles(styled: Optional[dict] = None) -> list:
    """How names are styled by role, as (the TeX before the name, after it, whether the role is one of MISSING)

    `styled` is {role: "KJNAME" in the role's style}, as a walkthrough's
    kernel gives it; without it, kiloJoule's defaults."""
    if styled is None:
        try:
            from kilojoule import styles
        except ImportError:
            return []
        styled = {role: styles.DEFAULTS[role].apply("KJNAME") for role in MISSING + FOUND}
    found = []
    for role, text in styled.items():
        before, name, after = text.partition("KJNAME")
        if name and before and after.startswith("}"):  # the name is in a group of the style's
            found.append((before, after, role in MISSING))
    return sorted(set(found), key=lambda style: -len(style[0]))


def _unmarked(tex: str, styles: list) -> tuple:
    """`tex` with its names out of their styles, and how many were styled as having no value

    A name loses its mark when it gets a value: that alone isn't a change in what a line says."""
    count = 0
    for before, after, missing in styles:
        at = 0
        while (start := tex.find(before, at)) >= 0:
            at = inside = start + len(before)
            depth, end = 0, inside
            while end < len(tex) and depth >= 0:  # to the brace that closes the group the name is in
                if tex[end] == "\\":
                    end += 2
                    continue
                depth += (tex[end] == "{") - (tex[end] == "}")
                end += depth >= 0
            if tex.startswith(after, end):
                tex = tex[:start] + tex[inside:end] + tex[end + len(after):]
                at = start
                count += missing
    return tex, count


def _split(tex: str, separator: str) -> list:
    """`tex` cut at each `separator` (``\\\\`` or ``&``) that is its own: not in braces, nor in an environment inside it"""
    found, depth, inside, start, at = [], 0, 0, 0, 0
    while at < len(tex):
        if tex.startswith(("\\begin{", "\\end{"), at):
            inside += 1 if tex[at + 1] == "b" else -1
            at += 4
        elif not depth and not inside and tex.startswith(separator, at):
            found.append(tex[start:at])
            at += len(separator)
            start = at
        elif tex[at] == "\\":
            at += 2  # a command's first character, or an escaped one
        else:
            depth += (tex[at] == "{") - (tex[at] == "}")
            at += 1
    return found + [tex[start:]]


def _equation(text: str) -> Optional[tuple]:
    """An equation's environment as (how it opens, its rows, how it closes), or None if it isn't one"""
    whole = re.fullmatch(r"\s*(\\begin\{([a-z]+\*?)\})(.*)(\\end\{\2\})\s*", text, re.S)
    if not whole or whole.group(4) in whole.group(3):
        return None  # not one, or two of them run together
    return whole.group(1), _split(whole.group(3), "\\\\"), whole.group(4)


def _numbers(tex: str) -> list:
    """Where a row's numbers are: (start, end) of each that is math, not part of a word, a subscript or a length"""
    hidden = []
    for opens in (WORDS, SUBSCRIPT):
        at = 0
        while found := opens.search(tex, at):
            at = _closes(tex, found.end())
            hidden.append((found.start(), at))
    return [number.span() for number in NUMBER.finditer(tex)
            if not any(start <= number.start() < end for start, end in hidden)]


def _outline(tex: str, styles: list) -> str:
    """A row, or a line of text, with its numbers and its names' styles taken out: what it says, whatever the values"""
    tex = _unmarked(tex, styles)[0]
    for start, end in reversed(_numbers(tex)):
        tex = tex[:start] + "#" + tex[end:]
    return re.sub(r"\s+", "", re.sub(r"\blines? \d+(?:(?:, | and )\d+)*", "line #", tex))


def _said(text: str, styles: list) -> str:
    """A piece's text as it's compared with what it was: a line's number in it may move, and a mark may go"""
    plain = _unmarked(text, styles)[0]
    return re.sub(r"\s+", " ", re.sub(r"\blines? \d+(?:(?:, | and )\d+)*", "line #", plain)).strip()


def _mark_row(row: str) -> str:
    """A row of an equation with each of its sides marked, the sign it starts with left out"""
    cells = []
    for cell in _split(row, "&"):
        lead = RELATION.match(cell).end()
        end = ROW_END.search(cell, lead)
        stop = end.start() if end else len(cell)
        core = cell[lead:stop].strip()
        cells.append(cell[:lead] + CHANGED % core + " " + cell[stop:] if core else cell)
    return "&".join(cells)


def _mark_numbers(row: str, which: list) -> str:
    """A row with the numbers at the places `which` (their order in the row) marked"""
    spans = _numbers(row)
    for n in sorted(which, reverse=True):
        start, end = spans[n]
        row = row[:start] + CHANGED % row[start:end] + row[end:]
    return row


def _key(piece: Piece, styles: list) -> tuple:
    """What pairs a piece with itself a step earlier: its kind and what it says first"""
    if piece.ready:
        return "ready", piece.text
    equation = _equation(piece.text) if piece.kind == "math" else None
    return piece.kind, _outline(equation[1][0] if equation else piece.text, styles)


def _pairs(before: list, after: list) -> dict:
    """Which of `before` each of `after` is, in order: {index in after: index in before}"""
    from difflib import SequenceMatcher

    matcher = SequenceMatcher(None, before, after, autojunk=False)
    return {j: i for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag == "equal"
            for i, j in zip(range(i1, i2), range(j1, j2))}


def _compare(before: list, after: list, styles: list) -> None:
    """Mark what in the pieces `after` isn't in `before`, the same statement's pieces (or the cell's own) a step earlier

    A piece that wasn't there is marked whole. In an equation that was, a
    row that wasn't is marked, and in a row that says the same with other
    numbers, those numbers."""
    same = _pairs([_key(piece, styles) for piece in before], [_key(piece, styles) for piece in after])
    for j, piece in enumerate(after):
        old = before[same[j]] if j in same else None
        equation = _equation(piece.text) if piece.kind == "math" else None
        if equation is None:
            if old is None or (not piece.ready and _said(old.text, styles) != _said(piece.text, styles)):
                piece.mark = "changed"
            continue
        rows = equation[1]
        was = (_equation(old.text) or ("", [], ""))[1] if old is not None else []
        paired = _pairs([_outline(row, styles) for row in was], [_outline(row, styles) for row in rows])
        piece.rows = []
        for n, row in enumerate(rows):
            if n not in paired:
                piece.rows.append("row" if row.strip() else None)
                continue
            (plain, marks), (plain_was, marks_was) = _unmarked(row, styles), _unmarked(was[paired[n]], styles)
            if re.sub(r"\s+", "", plain) == re.sub(r"\s+", "", plain_was):
                piece.rows.append("row" if marks > marks_was else None)  # a name that is unknown again
                continue
            now, then = _numbers(plain), _numbers(plain_was)
            which = [k for k, ((a, b), (c, d)) in enumerate(zip(now, then))
                     if re.sub(r"\s+", "", plain[a:b]) != re.sub(r"\s+", "", plain_was[c:d])]
            # the numbers are marked in the row as it's written: they have to be the same ones there
            piece.rows.append(which if which and len(_numbers(row)) == len(now) else "row")
        if any(piece.rows):
            piece.mark = "changed"


def _blocks(text: str) -> list:
    """Markdown cut into the blocks its blank lines make, an equation, a code block or a table kept whole"""
    found, open_ = [], ""
    for chunk in re.split(r"\n[ \t]*\n+", text.strip("\n")):
        if not chunk.strip() and not open_:
            continue
        whole = open_ + chunk
        unfinished = (len(re.findall(r"\\begin\{", whole)) > len(re.findall(r"\\end\{", whole))
                      or len(re.findall(r"^[ \t]*(?:```|~~~)", whole, re.M)) % 2
                      or any(len(re.findall(rf"<{tag}\b", whole)) > len(re.findall(rf"</{tag}>", whole))
                             for tag in ("table", "div", "details", "pre", "figure")))
        if unfinished:
            open_ = whole + "\n\n"
        else:
            found.append(whole)
            open_ = ""
    if open_.strip():
        found.append(open_.rstrip("\n"))
    return found


def pieces(text: str) -> list:
    """The Markdown kiloJoule showed for a cell, as its pieces, each with the lines of the cell it's from

    The lines are in kiloJoule's marks (LINE_MARK), which are taken out."""
    item = re.compile(r"(?:[-*+]|\d+[.)])[ \t]+\S")
    found = []

    def take(markdown, first=0, last=0):
        for block in _blocks(markdown):
            lines = block.split("\n")
            if block.lstrip().startswith(("\\begin{", "$$")):
                kind = "math"
            elif item.match(lines[0]) and all(item.match(line) or line[:1] in " \t" for line in lines):
                starts = [n for n, line in enumerate(lines) if item.match(line)] + [len(lines)]
                found.extend(Piece("item", "\n".join(lines[a:b]), first, last) for a, b in zip(starts, starts[1:]))
                continue
            else:
                kind = "other" if block.lstrip().startswith(("<", "```", "~~~", "|")) or block.startswith("    ") else "text"
            found.append(Piece(kind, block, first, last))

    at = 0
    for mark in LINE_MARK.finditer(text):
        take(text[at:mark.start()])
        take(mark.group(3), int(mark.group(1)), int(mark.group(2) or mark.group(1)))
        at = mark.end()
    take(text[at:])
    return found


def _parts(outputs: Optional[list], whole: bool = False) -> list:
    """A cell's outputs as pieces: the Markdown's own (or, with `whole`, all of it as one), and each other output as one"""
    found = []
    for output in outputs or ():
        if output.output_type == "stream":
            found.append(Piece("other", f"<pre>{html.escape(output.text.rstrip())}</pre>", ready=True))
            continue
        data = output.data
        if "text/markdown" in data and whole:
            found.append(Piece("text", LINE_MARK.sub(lambda mark: mark.group(3), data["text/markdown"])))
        elif "text/markdown" in data:
            found.extend(pieces(data["text/markdown"]))
        elif "text/html" in data:
            found.append(Piece("other", re.sub(r"\$([^$\n]+)\$", r"\\(\1\\)", data["text/html"]), ready=True))
        elif "image/png" in data:
            found.append(Piece("other", f'<img src="data:image/png;base64,{data["image/png"].strip()}" alt="">',
                               ready=True))
        elif data.get("text/plain", "").strip() and not ADDRESS.fullmatch(data["text/plain"]):
            found.append(Piece("other", f"<pre>{html.escape(data['text/plain'].rstrip())}</pre>", ready=True))
    return found


def _written(piece: Piece) -> str:
    """A piece's Markdown, with what changed in it marked"""
    if piece.mark != "changed" or piece.ready:
        return piece.text
    if piece.kind == "math":
        if _equation(piece.text) is None:
            return piece.text  # one with no rows to mark: its band says it changed
        opens, rows, closes = _equation(piece.text)
        marked = [row if not how else _mark_row(row) if how == "row" else _mark_numbers(row, how)
                  for row, how in zip(rows, piece.rows)]
        written = opens + "\\\\".join(marked) + closes
        return written.replace("\\class{kj-chg}", "\\class{kj-chg kept}") if piece.kept else written
    if piece.kind in ("item", "text"):
        lead = re.match(r"(?:[-*+]|\d+[.)])[ \t]+" if piece.kind == "item" else r"(?:#{1,6}[ \t]+)?", piece.text).end()
        return (piece.text[:lead] + f'<span class="kj-chg{" kept" if piece.kept else ""}"><span class="vh">changed: </span>'
                + piece.text[lead:] + "</span>")
    return piece.text


def _band(piece: Piece) -> str:
    """The band a piece is shown in: "new", "changed" for one that can't be marked inside, or none; with "kept" after it
    for one that a substep earlier had too"""
    kept = " kept" if piece.kept else ""
    if piece.mark == "new":
        return "new" + kept
    whole = piece.ready or piece.kind == "other" or (piece.kind == "math" and _equation(piece.text) is None)
    return "changed" + kept if piece.mark == "changed" and whole else ""


def shown(outputs: list, render: Callable[[str], str], lines: Optional[list] = None, before: Optional[tuple] = None,
          styles: Optional[list] = None, top: int = 2, seen: Optional[set] = None, fresh: bool = False) -> str:
    """A cell's outputs as HTML

    With `lines`, the cell's lines as `tracked` gives them, what the
    lines new in this step show is marked as theirs. With `before` too,
    the outputs and the lines of the step before, what else isn't as it
    was then is marked as changed: in what a statement that was there
    shows now, and in what is no statement's (the solver's report, the
    unknowns left, a plot). `styles` is how the notebook styles a name
    by its role (`name_styles`): a name that only lost its mark hasn't
    changed.

    `top` is which line of the cell the first of `lines` is: the second,
    after ``%%kilojoule``. In a step with substeps, `seen` is a set of
    what the substeps so far have marked, which this adds to: what's in it
    already is still marked, and as kept. With `fresh`, the whole cell is
    the step's, and so is all it shows."""
    from itertools import groupby

    parts = _parts(outputs)
    lines = lines or []
    styles = name_styles() if styles is None else styles

    def by_statement(found, cell):
        """Pieces by the number of the line their statement starts on: None for what is no statement's"""
        grouped = {}
        for piece in found:
            inside = top <= piece.first < len(cell) + top
            grouped.setdefault(cell[piece.first - top][2] if inside else None, []).append(piece)
        return grouped

    for name, group in by_statement(parts, lines).items():
        for piece in group:
            if fresh or name is not None and any(new for _, new, _ in lines[piece.first - top:piece.last - top + 1]):
                piece.mark = "new"
    if before is not None:
        was = by_statement(_parts(before[0]), before[1] or [])
        for name, group in by_statement([piece for piece in parts if not piece.mark], lines).items():
            _compare(was.get(name, []), group, styles)
    if seen is not None:
        for piece in parts:
            if piece.mark:
                said = (piece.mark, piece.text, repr(piece.rows))
                piece.kept = said in seen
                seen.add(said)
    if not any(piece.mark for piece in parts):
        parts = _parts(outputs, whole=True)  # nothing to mark: the Markdown goes to the renderer as kiloJoule wrote it
    found = []
    for band, group in groupby(parts, key=_band):
        body, text, last = [], "", None
        for piece in group:
            if piece.ready:
                body += [render(text)] * bool(text) + [piece.text]
                text = ""
            else:
                # a list's items stay one list
                text += ("" if not text else "\n" if piece.kind == last.kind == "item" else "\n\n") + _written(piece)
            last = piece
        body += [render(text)] * bool(text)
        said = {"new": "from the added lines: ", "changed": "changed: "}.get(band.partition(" ")[0])
        found.append(f'<div class="kj-part {band}"><span class="vh">{said}</span>' + "\n".join(body) + "</div>"
                     if band else "\n".join(body))
    return "\n".join(found)


def voices(walkthrough: Walkthrough, folder: Union[str, Path]) -> list:
    """Each step's recording as (kind of sound, its bytes), or None: read from beside the walkthrough's file"""
    found = []
    for number, step in enumerate(walkthrough.steps, 1):
        if not step.voice:
            found.append(None)
            continue
        path = Path(folder) / step.voice
        if not path.is_file():
            raise WalkthroughError(f"{walkthrough.name}, step {number} ({step.title}): "
                                   f"its recording, {step.voice}, isn't at {path}")
        found.append((SOUNDS[path.suffix[1:].lower()], path.read_bytes()))
    return found


def size(kind: str, data: bytes) -> tuple:
    """A picture's width and height, in its own units: the page needs their ratio"""
    if kind == "image/svg+xml":
        text = data.decode("utf-8", "replace")
        box = re.search(r'viewBox="[\d.eE+-]+[\s,]+[\d.eE+-]+[\s,]+([\d.eE+]+)[\s,]+([\d.eE+]+)"', text)
        if box:
            return float(box.group(1)), float(box.group(2))
        sides = [re.search(rf'<svg[^>]*\b{side}="([\d.]+)', text) for side in ("width", "height")]
        return (float(sides[0].group(1)), float(sides[1].group(1))) if all(sides) else (4.0, 3.0)
    from PIL import Image

    with Image.open(io.BytesIO(data)) as picture:
        return picture.size


def pictures(walkthrough: Walkthrough, folder: Union[str, Path]) -> dict:
    """The pictures the steps show, each read once: {its file as named: (kind, bytes, width, height)}"""
    found = {}
    for number, step in enumerate(walkthrough.steps, 1):
        if not step.picture or step.picture[1] in found:
            continue
        path = Path(folder) / step.picture[1]
        if not path.is_file():
            raise WalkthroughError(f"{walkthrough.name}, step {number} ({step.title}): "
                                   f"its picture, {step.picture[1]}, isn't at {path}")
        kind, data = IMAGES[path.suffix[1:].lower()], path.read_bytes()
        found[step.picture[1]] = (kind, data, *size(kind, data))
    return found


def inline(text: str, folder: Union[str, Path], name: str) -> str:
    """A page's HTML with the pictures its text names put inside it, so the page is still one file"""
    import base64

    def held(match):
        source = html.unescape(match.group(2))
        if re.match(r"(?:[a-z][a-z0-9+.-]*:|//|#)", source, re.I):
            return match.group(0)  # on the web, or already inside
        path = Path(folder) / unquote(source.split("#")[0])
        kind = IMAGES.get(path.suffix[1:].lower())
        if not kind or not path.is_file():
            raise WalkthroughError(f"{name}: the picture {source} in its text isn't at {path}")
        return f'{match.group(1)}src="data:{kind};base64,{base64.b64encode(path.read_bytes()).decode("ascii")}"'

    return re.sub(r'(<img\b[^>]*?)src="([^"]+)"', held, text)


def seconds(step: Step) -> int:
    """How long a step stays up when the walkthrough plays: time to read it, and to look"""
    words = len(re.findall(r"\w+", step.title + " " + step.text))
    return round(min(max(2 + words / 4, 5), 14))


def header(title: str, stated: str, typing: bool = True) -> str:
    """The page's head: the walkthrough's title and the problem's statement, as HTML

    A statement that takes much of a window can be folded away, so the steps have the room."""
    words = re.sub(r"<[^>]+>", " ", stated).split()
    stated = f'<div class="kj-statement">{stated}</div>'
    if "<img" in stated or len(words) > LONG:
        stated = f'<details class="kj-problem" open><summary>The problem</summary>{stated}</details>'
    return (f'<header class="kj-head"{"" if typing else ' data-typing="off"'}>'
            f"<h1>{html.escape(title)}</h1>{stated}</header>")


def hear(recording: Optional[tuple]) -> str:
    """A step's recording, as `voices` gives it, in the page

    Without the script it's the browser's own player; with it, the Listen button and Play."""
    import base64

    if not recording:
        return ""
    return ('<p class="kj-hear"><button type="button" class="kj-listen" aria-pressed="false">'
            "\u25B6 Listen</button>"
            f'<audio class="kj-voice" controls preload="metadata" '
            f'src="data:{recording[0]};base64,{base64.b64encode(recording[1]).decode("ascii")}">'
            "</audio></p>")


def key(out: str) -> str:
    """What the marks in what a cell shows mean, for the marks it has"""
    return "".join(f'<span class="kj-key {kind}">{says}</span>' for kind, there, says in (
        ("new", ('class="kj-part new',), "from the added lines"),
        ("changed", ("kj-chg", 'class="kj-part changed'), "changed by them")) if any(t in out for t in there))


class Pictures:
    """The pictures the steps show, each in the page once, and how far down each has been shown so far

    :param held: what `pictures` gives
    """

    def __init__(self, held: dict) -> None:
        self.held, self.order, self.seen = held, list(held), {}

    def rules(self) -> str:
        """The page's style for them: each is a rule that a step's panel takes by its class"""
        import base64

        if not self.order:
            return ""
        return "<style>\n" + "\n".join(
            f'.kj-pic-{self.order.index(file) + 1} {{ background-image: '
            f'url("data:{kind};base64,{base64.b64encode(data).decode("ascii")}"); }}'
            for file, (kind, data, _, _) in self.held.items()) + "\n</style>"

    def panel(self, picture: tuple) -> str:
        """A step's picture, in its panel

        What earlier steps uncovered is paler, beside what this one uncovers. A step that uncovers
        nothing more (the same picture again, as far down or less) shows it at its full strength."""
        what, file, upto = picture
        _, _, width, height = self.held[file]
        already = self.seen.get(file, 0)
        self.seen[file] = max(already, upto)
        paler = already if upto > already else 0
        said = html.escape(what or "Picture")
        part = "" if upto >= 100 else f", its top {upto}%"
        return (f'<div class="kj-hand"><p class="kj-label">{said}</p>'
                f'<div class="kj-pic kj-pic-{self.order.index(file) + 1}" role="img" aria-label="{said}{part}" '
                f'style="aspect-ratio: {width:g} / {height * upto / 100:g}; '
                f'--seen: {100 * paler / upto:.4g}%"></div></div>')


def section(number: int, total: int, walkthrough_title: str, title: str, said: str, work: str, seconds: int,
            more: str = "") -> str:
    """A step's part of the page

    :param said: its text, as HTML
    :param work: its panels, as HTML: a ``div`` of class ``kj-work``, or several (the player's page says how)
    :param more: attributes of the section's own
    """
    return (f'<section class="kj-step" data-seconds="{seconds}"{more} '
            f'aria-label="Step {number} of {total}: {html.escape(title)}">'
            f'<p class="kj-where"><span class="kj-where-title">{html.escape(walkthrough_title)}</span>'
            f"<span>Step {number} of {total}</span></p>"
            f'<div class="kj-say"><h2>{number}. {html.escape(title)}</h2>{said}</div>'
            f"{work}</section>")


def digest(source: str) -> str:
    """What says which source a page was built from"""
    return hashlib.sha256(source.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def page(walkthrough: Walkthrough, outputs: list, source_name: str, recordings: Optional[list] = None,
         shown_pictures: Optional[dict] = None, folder: Union[str, Path, None] = None,
         look: Optional[Look] = None, carried: bool = True) -> str:
    """The page: every step, with the player's styles and script around them

    ``recordings`` is what ``voices`` gives and ``shown_pictures`` what
    ``pictures`` gives: the page holds them itself, so it stays one file.
    With ``folder``, the walkthrough's own, pictures named in the text are
    put inside it too. ``look`` is its theme and its code's colors, and
    ``carried`` is as `mathjax` takes it."""
    look = look or Look(walkthrough.theme, folder or walkthrough.folder)
    render = markdown(look)

    def listing(lines, label, gone=None):
        rows = [row(look.lines(walkthrough.cell)[0], "magic")] if walkthrough.cell and gone is not None else []
        marked = look.lines("\n".join(text for text, _, _ in lines), walkthrough.language) if lines else []
        for (text, new, name), line in zip(lines, marked):
            old = (gone or {}).get(name)
            if old is not None:
                rows.append(row(look.lines(old, walkthrough.language)[0], "old"))
            rows.append(row(line, "new" if new else "", retyped(old, text) if old is not None else None))
        return f'<pre aria-label="{html.escape(label)}">{"".join(rows)}</pre>'

    total = len(walkthrough.steps)
    given = ""
    if walkthrough.setup:
        count = len(walkthrough.setup.split("\n"))
        said = "The cell before it: the givens" if walkthrough.runs else "What comes before it"
        given = (f'<details class="kj-given"><summary>{said} ({count} lines)</summary>'
                 + listing([(text, False, 0) for text in walkthrough.setup.split("\n")], "The first cell") + "</details>")
    held = Pictures(shown_pictures or {})
    # with no code anywhere it's a set of slides: a step is its text, with its picture if it has one
    slides = not walkthrough.setup and not any(step.adds or step.output for step in walkthrough.steps)
    parts = [held.rules()] if held.order else []
    parts += [header(walkthrough.title, render(walkthrough.statement), walkthrough.typing),
              bar([step.title for step in walkthrough.steps])]
    recordings = recordings or [None] * total
    before = None  # what the last step with a cell showed, and its cell
    for number, (step, (lines, gone), output, recording) in enumerate(
            zip(walkthrough.steps, _grown(walkthrough), outputs, recordings), 1):
        rows = listing(lines, f"The {'solving cell' if walkthrough.runs else 'code'} at this step", gone)
        out = shown(output, render, lines, before, walkthrough.styles or None) if output else ""
        if output:
            before = (output, lines)
        marks = key(out)
        if not walkthrough.runs:
            out = f"<pre>{html.escape(step.output.rstrip())}</pre>" if step.output else ""
        work = (f'<div class="kj-code"><p class="kj-label">The {"cell" if walkthrough.runs else "code"} so far</p>'
                f'{given}{rows}</div>'
                f'<div class="kj-out"><p class="kj-label">kiloJoule shows{marks}</p>'
                f'<div class="kj-out-box">{out or "<p class=kj-nothing>Nothing yet: the cell is empty.</p>"}</div></div>')
        picture = layout = ""
        if not walkthrough.runs:
            work = work.replace("kiloJoule shows", "What it shows")
            if not out:  # the code has the width, or the width the picture leaves it
                work, layout = work[:work.index('<div class="kj-out">')], " only-code"
        if step.picture and step.picture[1] in held.held:
            picture = held.panel(step.picture)
            # a step with a picture and no cell yet is the picture alone: a view of a program, or a first sketch
            layout = " with-pic" if lines else " only-pic"
            if not lines:
                work = ""
        elif slides:
            work, layout = "", " only-text"
        parts.append(section(number, total, walkthrough.title, step.title, hear(recording) + render(step.text),
                             f'<div class="kj-work{layout}">{picture}{work}</div>', seconds(step)))
    return document(walkthrough.title, "\n".join(parts), source_name, digest(walkthrough.source), look, folder,
                    carried)


def browse(program: str, options: list, address: str, target: Path, whole: Callable[[bytes], bool]) -> None:
    """Have a browser with no window open a page and write a file

    A browser can take half a minute to close after the file is there, so
    it's told to end then, and isn't waited for: when `whole`, which is
    given the file's bytes, says it's all there. Edge can also start itself
    again as it opens, and the one that was asked ends at once: a switch
    in `PLAIN` has it not to, and if one does anyway, the file is still
    waited for."""
    def written():
        try:
            return whole(target.read_bytes())
        except OSError:  # not there, or still being written
            return False

    _sweep()
    profile = tempfile.mkdtemp(prefix=PROFILE)
    asked = subprocess.Popen([program, "--headless=new", *PLAIN, f"--user-data-dir={profile}", *options, address],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    _STARTED.append((asked, Path(profile)))
    try:
        until = time.monotonic() + LONGEST_WAIT
        while not written():
            if asked.poll() or time.monotonic() > until:
                raise WalkthroughError(f"{Path(program).name} didn't write {target.name}")
            time.sleep(0.1)
    finally:
        _end(asked)


def _end(asked: subprocess.Popen) -> None:
    """End a browser and the processes it works with, which can go on without it"""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(asked.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        import signal

        try:
            os.killpg(asked.pid, signal.SIGKILL)
        except ProcessLookupError:  # it's ended already
            pass


@functools.cache  # once
def _sweep() -> None:
    """Delete the folders earlier builds' browsers still had open when the build was done, and this one's at its end"""
    atexit.register(_tidy)
    for folder in Path(tempfile.gettempdir()).glob(f"{PROFILE}*"):
        try:
            if time.time() - folder.stat().st_mtime > 2*LONGEST_WAIT:  # not one that another build is using now
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


def _tidy(seconds: float = 5) -> None:
    """Delete the folders of the browsers this started, as they close, for so many seconds at most"""
    until = time.monotonic() + seconds
    left = [folder for _, folder in _STARTED]
    while left and time.monotonic() < until:
        for folder in left:
            shutil.rmtree(folder, ignore_errors=True)
        left = [folder for folder in left if folder.exists()]
        time.sleep(0.2 if left else 0)


def stills(path: Path, count: Union[int, list], program: str) -> list:
    """A picture of each step of a built page, all of one size

    Every frame of a GIF is as tall as its tallest, so a step past `STILL_TALLEST` has its panels scrolled to
    what it adds, as on the page.

    :param count: how many steps the page has, or a list of what to take: (a step's number, which of its stages, from 0)
    """
    from PIL import Image, ImageChops

    from concurrent.futures import ThreadPoolExecutor

    def still(asked):
        number, stage = asked
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            shot = Path(folder) / "still.png"
            browse(program, ["--hide-scrollbars", f"--force-device-scale-factor={SCALE}",
                             f"--window-size={STILL_WIDTH},3000", "--virtual-time-budget=15000", f"--screenshot={shot}"],
                   f"{path.resolve().as_uri()}?still&tall={STILL_TALLEST}"
                   + ("" if stage is None else f"&stage={stage}") + f"#{number}",
                   shot, lambda data: b"IEND" in data[-16:])
            picture = Image.open(shot).convert("RGB")
        box = ImageChops.difference(picture, Image.new("RGB", picture.size, "white")).getbbox()
        if box is None:
            raise WalkthroughError(f"{path.name}: the picture of step {number} is empty")
        return picture.crop((0, 0, picture.width, min(box[3] + round(14 * SCALE), picture.height)))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        pictures = list(pool.map(still, [(n, None) for n in range(1, count + 1)] if isinstance(count, int) else count))
    height = max(picture.height for picture in pictures)
    frames = []
    for picture in pictures:
        frame = Image.new("RGB", (picture.width, height), "white")
        frame.paste(picture, (0, 0))
        frames.append(frame)
    return frames


def handout(path: Path, count: int, program: str, paper: str = "letter") -> tuple:
    """A built page as a PDF with a step on each page, printed by the browser; gives its path and a note, if any

    The note says when the PDF hasn't a page for each step: a step taller than the paper runs on."""
    target = path.with_suffix(".pdf")
    target.unlink(missing_ok=True)  # so one from an earlier build isn't taken for this one's
    # the whole path: a browser reads a relative one from a folder of its own
    browse(program, ["--no-pdf-header-footer", "--virtual-time-budget=20000", f"--print-to-pdf={target.resolve()}"],
           path.resolve().as_uri() + PAPERS[paper], target, lambda data: b"%%EOF" in data[-32:])
    note = None
    try:  # pypdf comes with kiloJoule's grading and test requirements, not with kiloJoule
        from pypdf import PdfReader
    except ImportError:
        return target, note
    printed = len(PdfReader(target).pages)
    if printed != count:
        note = (f"{target.name} has {printed} pages for {count} steps: a step is taller than a page of "
                f"{paper} paper. Shorter steps, or fewer lines shown in one, keep each to its page.")
    return target, note


def write_gif(frames: list, times: list, path: Path) -> None:
    """The stills as a GIF, each up for its step's time; the last one longer, then around again"""
    from PIL import Image

    colors = [frame.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for frame in frames]
    buffer = io.BytesIO()
    colors[0].save(buffer, "GIF", save_all=True, append_images=colors[1:], loop=0, optimize=True,
                   duration=[1000 * time for time in times[:-1]] + [1500 * times[-1]])
    path.write_bytes(buffer.getvalue())


def browser(given: Optional[str] = None) -> Optional[str]:
    """The browser that makes the GIF and the PDF: Edge, Chrome or Chromium, wherever it is, or None"""
    for name in [given] if given else BROWSERS:
        found = shutil.which(name) or (name if Path(name).is_file() else None)
        if found:
            return found
    return None


def heavy(name: str, recordings: list, shown_pictures: dict, log: Log) -> None:
    """Say when what a page holds is heavier than it needs to be"""
    weight = sum(len(recording[1]) for recording in recordings if recording)
    if weight > HEAVY:
        log(f"{name}: its recordings are {weight / 1e6:.1f} MB, all inside the page. Speech keeps well as "
            "MP3 or M4A at 32 to 48 kbit/s, about 0.3 MB a minute.")
    weight = sum(len(data) for _, data, _, _ in shown_pictures.values())
    if weight > HEAVY:
        log(f"{name}: its pictures are {weight / 1e6:.1f} MB, all inside the page. A picture 1600 pixels "
            "wide is enough for a panel; a photograph keeps well as a JPEG.")


def write(built: Path, text: str, frames: list, steps: int, program: Optional[str] = None, gif: bool = True,
          pdf: bool = True, paper: str = "letter", log: Log = print) -> list:
    """Write a page and, when there's a browser for them, its GIF and its PDF; gives the files' paths

    :param built: where the page goes; the others go beside it
    :param frames: the GIF's frames, as (a step's number, which of its stages or None, for how many seconds)
    :param steps: how many steps the page has
    """
    built.parent.mkdir(parents=True, exist_ok=True)
    built.write_text(text, encoding="utf-8", newline="\n")
    made = [built]
    if gif and program:
        pictures = stills(built, [(number, stage) for number, stage, _ in frames], program)
        write_gif(pictures, [time for _, _, time in frames], built.with_suffix(".gif"))
        made.append(built.with_suffix(".gif"))
    if pdf and program:
        printed, note = handout(built, steps, program, paper)
        made.append(printed)
        if note:
            log(note)
    return made


def named(source: Path) -> str:
    """What a page says it's made from: its source's path in this checkout, or its name"""
    try:
        return source.resolve().relative_to(HOME).as_posix()
    except ValueError:
        return source.name


def build(source: Path, folder: Union[str, Path], program: Optional[str] = None, gif: bool = True, pdf: bool = True,
          paper: str = "letter", log: Log = print, theme: Optional[str] = None, name: Optional[str] = None) -> list:
    """Build the page of a walkthrough's Markdown file and, when there's a browser for them, its GIF and its PDF

    They're named for the file, or `name`."""
    from concurrent.futures import ThreadPoolExecutor

    walkthrough = parse(source.read_text(encoding="utf-8"), source.stem,
                        course_look(source, lambda note: log(f"{source.stem}: {note}")))
    walkthrough.folder = str(source.resolve().parent)
    look = Look(walkthrough.theme if theme is None else theme, walkthrough.folder,
                lambda note: log(f"{source.stem}: {note}"))
    cells = stages(walkthrough)
    # each different cell is run once, in a kernel of its own, a few at a time;
    # a step that adds nothing shows what the one before it does
    distinct = {tuple(line for line, _ in cell): cell for cell in cells if cell and walkthrough.runs}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        ran = dict(zip(distinct, pool.map(lambda cell: run(walkthrough, cell), distinct.values())))
    outputs = [ran.get(tuple(line for line, _ in cell)) for cell in cells]
    for number, step in enumerate(walkthrough.steps, 1):
        log(f"{source.stem}: step {number} of {len(walkthrough.steps)}, {step.title}")
    recordings = voices(walkthrough, source.parent)
    shown_pictures = pictures(walkthrough, source.parent)
    heavy(source.stem, recordings, shown_pictures, log)
    return write(Path(folder) / f"{name or source.stem}.html",
                 page(walkthrough, outputs, named(source), recordings, shown_pictures, source.parent, look),
                 [(number, None, seconds(step)) for number, step in enumerate(walkthrough.steps, 1)],
                 len(walkthrough.steps), program, gif, pdf, paper, log)
