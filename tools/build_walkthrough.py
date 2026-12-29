"""Build walkthroughs: a solution developed a step at a time, as a page to
step through and as an animated picture

    python tools/build_walkthrough.py [FILE ...] [-o FOLDER] [--no-gif] [--no-pdf]
                                      [--paper letter|a4] [--theme NAME] [--browser PATH]
    python tools/build_walkthrough.py --list-themes

A walkthrough is written as a Markdown file (``docs/walkthroughs/*.md``,
which this builds when no file is named) that also reads as a lesson:

- its ``# Title``, then the problem's statement;
- a ``python setup`` code block: the notebook's first cell, with the givens;
- a ``## Heading`` for each step, the text that goes with it, and
  ``python`` code blocks with the lines the step adds to the solving cell.
  A block says where its lines go after ``python``: ``top``, ``end`` (the
  default), ``above TEXT``, ``below TEXT`` or ``replace TEXT``, where TEXT
  is how the one line it means starts;
- for a step that is read aloud, ``![narration](clip.mp3)`` in the step: a
  recording of its text. The page's Play then plays each step's clip and
  moves on when it ends, with the step's text as the captions.
  tools/record_narration.py records the clips and writes these lines;
- a picture on a line of its own in a step, ``![Worked by hand](page.png)``,
  is shown beside the step's cell: hand work, or a view of a program.
  ``page.png#to-40`` shows the picture's top 40%, so one page of hand work
  can be uncovered a part at a time. A walkthrough whose steps have
  pictures and no code is a tour: a guide to an interface.

Its front matter can name a ``theme``: one of those that come with this
(``--list-themes``), or the colors in ``themes/NAME.css`` beside the file or
in a folder above it; the ``language`` its code is in,
when it isn't Python; and ``typing: off``. Code in another language isn't
run: what a step shows is written in the step, in an ``output`` block.

Each step's cell is run in a kernel of its own, as a notebook beside the
walkthrough's file, run from the top, would give it, and what kiloJoule
shows is kept. So a ``kilojoule.toml`` above the file applies to it. A step that raises or
warns stops the build. In what a step shows, the part that comes from the
lines the step adds is marked as those lines are, and what else is other
than it was a step earlier (a line that has its numbers now, a number that
changed, a name the solver found) is marked in a second way. The results are

- ``NAME.html``: one page with every step. It's whole in one file, its
  recordings too (only MathJax is fetched), so it can be opened from a
  disk, put on any web server, or shown in a frame, as
  ``docs/walkthroughs.md`` does;
- ``NAME.gif``: the steps as an animated picture, for a README or a slide,
  where a script can't run;
- ``NAME.pdf``: the steps a page each, to print, hand out or read on a
  tablet. Its text is text, not a picture of it.

The picture and the PDF are made by Edge or Chrome, from the page.

docs/walkthroughs.md describes the file and the page.
"""

import argparse
import hashlib
import html
import io
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "docs" / "walkthroughs"
BUILT = ROOT / "docs" / "_static" / "walkthroughs"
PLAYER = Path(__file__).with_name("walkthrough_player.html")
MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"

FENCE = re.compile(r"^```")  # a code block's first line, in whatever language, and its last
#: the first line of a block whose lines the step adds: the walkthrough's language goes in it
CODE = r"^```+\s*{}(?![\w+-])[ \t]*(.*)$"
#: where a theme's and a language's files are: these folders, beside the walkthrough's file or above it
THEMES, LANGUAGES = "themes", "languages"
#: the themes that come with this. A course's own of the same name is used in place of one
COLORS = Path(__file__).with_name("walkthrough_themes")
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
#: what an equation's row can start with that stays outside a mark, so its spacing is the row's
RELATION = re.compile(r"\s*(?:(?:=|<|>|\\(?:approx|neq|ne|leq|geq|le|ge|equiv|sim|simeq|propto|to|rightarrow|Rightarrow)"
                      r"(?![A-Za-z]))\s*)?")
#: what ends a row and isn't part of what it says
ROW_END = re.compile(r"\\(?:tag|label|notag|nonumber)(?![A-Za-z])")
#: a mark in an equation: MathJax gives what's in it this class
CHANGED = "\\class{kj-chg}{%s}"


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
    def runs(self):
        return self.language in ("python", "py", "python3", "ipython")


def parse(text, name="walkthrough"):
    """The walkthrough a file's text describes"""
    lines = text.replace("\r\n", "\n").split("\n")
    settings = {}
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


def stages(walkthrough):
    """The solving cell at each step: a list of its lines as (text, new in this step)"""
    return [[(text, new) for text, new, _ in cell] for cell in tracked(walkthrough)]


def tracked(walkthrough):
    """The solving cell at each step, its lines as (text, new in this step, the line's number)

    A line keeps its number from the step that adds it on, wherever later
    steps move it to, so what it shows at one step can be set beside what
    it showed a step earlier. A line a step replaces is a new line."""
    return [cell for cell, _ in _grown(walkthrough)]


def _grown(walkthrough):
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


def beside(folder, *names):
    """A file by the first of these names that is in the folder or in one above it, or None"""
    if folder:
        here = Path(folder).resolve()
        for place in (here, *here.parents):
            for name in names:
                if (place / name).is_file():
                    return place / name
    return None


def themes():
    """The themes that come with this: {name: what it looks like, from the comment its file starts with}"""
    return {file.stem: file.read_text(encoding="utf-8").split("*/")[0].removeprefix("/*").strip()
            for file in sorted(COLORS.glob("*.css"))}


class Look:
    """How a page looks: its theme's colors, and its code colored by the language it's in

    :param theme: a theme's name: ``themes/NAME.css`` in `folder` or a folder
        above it, or one of `themes`. One that's neither is said to `log`,
        and the page has kiloJoule's own look
    :param log: what notes for whoever builds the page are given to. Nothing
        of them is in the page
    """

    def __init__(self, theme="", folder=None, log=None):
        from pygments.util import ClassNotFound

        self.folder, self.log = folder, log or (lambda note: None)
        self.lexers, self.colors = {}, ""
        self.theme = theme.strip()
        if self.theme.lower() not in DEFAULT_THEMES:
            file = beside(folder, f"{THEMES}/{self.theme}.css") if re.fullmatch(r"[\w. -]+", self.theme) else None
            if not file and self.theme.lower() in themes():
                file = COLORS / f"{self.theme.lower()}.css"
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

    def lexer(self, language):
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

    def lines(self, code, language="python"):
        """Code as HTML, a line each. It's read whole, so a string or a comment of several lines is one"""
        from pygments import highlight

        marked = highlight(code, self.lexer(language), self.formats["syntax"]).split("\n")
        marked += [""] * (len(code.split("\n")) - len(marked))
        # a line too long for its panel wraps after an opening parenthesis, not inside a name
        return [re.sub(r'(<span class="p">\(</span>)', r"\1<wbr>", line) for line in marked[:len(code.split("\n"))]]

    def css(self):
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


def row(marked, kind="", typed=None):
    """A line of code in its panel, from its HTML

    :param kind: ``"new"``, ``"old"`` for one taken out, ``"magic"``,
        ``"gap"`` where lines are left out, or nothing
    :param typed: which of a new line's characters to type out, as
        `retyped` gives them; all of them without it
    """
    said = {"new": "added: ", "old": "removed: "}.get(kind)
    return (f'<span class="ln{" " + kind if kind else ""}"' + (f' data-typed="{typed[0]} {typed[1]}"' if typed else "") + ">"
            + (f'<span class="vh">{said}</span>' if said else "") + f"{marked or ' '}</span>")


def retyped(old, new):
    """Where a line that takes another's place differs from it, as (first, last + 1) of its characters

    Lines with little in common are typed whole."""
    first = len(os.path.commonprefix([old, new]))
    last = len(os.path.commonprefix([old[first:][::-1], new[first:][::-1]]))
    start, end = first, len(new) - last
    if first + last < 0.3 * len(new) or start == end:
        return 0, len(new)
    return start, end


def bar(titles):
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


def document(title, app, source_name, digest, look, folder=None):
    """A page around what's in it: the player's styles and script, and a look's

    :param app: the page's HTML: its header, `bar`, and a section for each step
    :param digest: what says which source the page was built from
    :param folder: where pictures named in the page are, to be put inside it
    """
    values = {"SOURCE": html.escape(source_name), "HASH": digest, "TITLE": html.escape(title),
              "PYGMENTS": look.css(), "MATHJAX": MATHJAX, "APP": app if folder is None else inline(app, folder, title)}
    return re.sub(r"%%(\w+)%%", lambda match: values[match.group(1)], PLAYER.read_text(encoding="utf-8"))


def run(walkthrough, cell):
    """What kiloJoule shows for one stage's cell: its outputs, from a kernel of its own"""
    import nbformat
    from nbclient import NotebookClient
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
    os.environ["PYTHONPATH"] = str(ROOT)  # the kernel's kiloJoule is this checkout's
    with tempfile.TemporaryDirectory() as folder:
        try:
            NotebookClient(notebook, timeout=300, kernel_name="python3",
                           resources={"metadata": {"path": walkthrough.folder or folder}}).execute()
        except CellExecutionError as error:
            raise WalkthroughError(f"{walkthrough.name}: this cell doesn't run:\n\n{source}\n\n"
                                   f"{str(error)[-600:]}") from None
    where, version = notebook.cells[0].outputs[0].text.split("\n")[:2]
    if Path(where).resolve().parent.parent != ROOT:
        raise WalkthroughError(f"{walkthrough.name}: ran with the kiloJoule in {where}, not this checkout's")
    for ran in notebook.cells[1:]:
        noise = "".join(o.get("text", "") for o in ran.outputs if o.output_type == "stream" and o.name == "stderr")
        if noise.strip():
            raise WalkthroughError(f"{walkthrough.name}: this cell warns:\n\n{ran.source}\n\n{noise.strip()[:600]}")
    import json

    walkthrough.styles = name_styles(json.loads(notebook.cells[3].outputs[0].text))
    # kiloJoule's version in an output, as kj.Sources() gives it, is the release's, not the working copy's
    released = re.search(r'^version: "?([^"\n]+)', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M).group(1)
    for output in notebook.cells[2].outputs:
        for kind in ("text/markdown", "text/plain"):
            if kind in output.get("data", {}):
                output.data[kind] = output.data[kind].replace(f"kiloJoule {version}", f"kiloJoule {released}")
    return notebook.cells[2].outputs


def markdown(look=None):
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


def _closes(text, start):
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


def name_styles(styled=None):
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


def _unmarked(tex, styles):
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


def _split(tex, separator):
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


def _equation(text):
    """An equation's environment as (how it opens, its rows, how it closes), or None if it isn't one"""
    whole = re.fullmatch(r"\s*(\\begin\{([a-z]+\*?)\})(.*)(\\end\{\2\})\s*", text, re.S)
    if not whole or whole.group(4) in whole.group(3):
        return None  # not one, or two of them run together
    return whole.group(1), _split(whole.group(3), "\\\\"), whole.group(4)


def _numbers(tex):
    """Where a row's numbers are: (start, end) of each that is math, not part of a word or a length"""
    hidden, at = [], 0
    while True:
        words = WORDS.search(tex, at)
        if not words:
            break
        at = _closes(tex, words.end())
        hidden.append((words.start(), at))
    return [number.span() for number in NUMBER.finditer(tex)
            if not any(start <= number.start() < end for start, end in hidden)]


def _outline(tex, styles):
    """A row, or a line of text, with its numbers and its names' styles taken out: what it says, whatever the values"""
    tex = _unmarked(tex, styles)[0]
    for start, end in reversed(_numbers(tex)):
        tex = tex[:start] + "#" + tex[end:]
    return re.sub(r"\s+", "", re.sub(r"\blines? \d+(?:(?:, | and )\d+)*", "line #", tex))


def _said(text, styles):
    """A piece's text as it's compared with what it was: a line's number in it may move, and a mark may go"""
    plain = _unmarked(text, styles)[0]
    return re.sub(r"\s+", " ", re.sub(r"\blines? \d+(?:(?:, | and )\d+)*", "line #", plain)).strip()


def _mark_row(row):
    """A row of an equation with each of its sides marked, the sign it starts with left out"""
    cells = []
    for cell in _split(row, "&"):
        lead = RELATION.match(cell).end()
        end = ROW_END.search(cell, lead)
        stop = end.start() if end else len(cell)
        core = cell[lead:stop].strip()
        cells.append(cell[:lead] + CHANGED % core + " " + cell[stop:] if core else cell)
    return "&".join(cells)


def _mark_numbers(row, which):
    """A row with the numbers at the places `which` (their order in the row) marked"""
    spans = _numbers(row)
    for n in sorted(which, reverse=True):
        start, end = spans[n]
        row = row[:start] + CHANGED % row[start:end] + row[end:]
    return row


def _key(piece, styles):
    """What pairs a piece with itself a step earlier: its kind and what it says first"""
    if piece.ready:
        return "ready", piece.text
    equation = _equation(piece.text) if piece.kind == "math" else None
    return piece.kind, _outline(equation[1][0] if equation else piece.text, styles)


def _pairs(before, after):
    """Which of `before` each of `after` is, in order: {index in after: index in before}"""
    from difflib import SequenceMatcher

    matcher = SequenceMatcher(None, before, after, autojunk=False)
    return {j: i for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag == "equal"
            for i, j in zip(range(i1, i2), range(j1, j2))}


def _compare(before, after, styles):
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


def _blocks(text):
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


def pieces(text):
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


def _parts(outputs, whole=False):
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
        elif data.get("text/plain", "").strip():
            found.append(Piece("other", f"<pre>{html.escape(data['text/plain'].rstrip())}</pre>", ready=True))
    return found


def _written(piece):
    """A piece's Markdown, with what changed in it marked"""
    if piece.mark != "changed" or piece.ready:
        return piece.text
    if piece.kind == "math":
        opens, rows, closes = _equation(piece.text)
        marked = [row if not how else _mark_row(row) if how == "row" else _mark_numbers(row, how)
                  for row, how in zip(rows, piece.rows)]
        return opens + "\\\\".join(marked) + closes
    if piece.kind in ("item", "text"):
        lead = re.match(r"(?:[-*+]|\d+[.)])[ \t]+" if piece.kind == "item" else r"(?:#{1,6}[ \t]+)?", piece.text).end()
        return (piece.text[:lead] + '<span class="kj-chg"><span class="vh">changed: </span>'
                + piece.text[lead:] + "</span>")
    return piece.text


def _band(piece):
    """The band a piece is shown in: "new", "changed" for one that can't be marked inside, or none"""
    if piece.mark == "new":
        return "new"
    whole = piece.ready or piece.kind == "other" or (piece.kind == "math" and _equation(piece.text) is None)
    return "changed" if piece.mark == "changed" and whole else ""


def shown(outputs, render, lines=None, before=None, styles=None):
    """A cell's outputs as HTML

    With `lines`, the cell's lines as `tracked` gives them, what the
    lines new in this step show is marked as theirs. With `before` too,
    the outputs and the lines of the step before, what else isn't as it
    was then is marked as changed: in what a statement that was there
    shows now, and in what is no statement's (the solver's report, the
    unknowns left, a plot). `styles` is how the notebook styles a name
    by its role (`name_styles`): a name that only lost its mark hasn't
    changed."""
    from itertools import groupby

    parts = _parts(outputs)
    lines = lines or []
    styles = name_styles() if styles is None else styles

    def by_statement(found, cell):
        """Pieces by the number of the line their statement starts on: None for what is no statement's"""
        grouped = {}
        for piece in found:
            inside = 2 <= piece.first < len(cell) + 2  # the cell's first line is line 2: line 1 is %%kilojoule
            grouped.setdefault(cell[piece.first - 2][2] if inside else None, []).append(piece)
        return grouped

    for name, group in by_statement(parts, lines).items():
        for piece in group:
            if name is not None and any(new for _, new, _ in lines[piece.first - 2:piece.last - 1]):
                piece.mark = "new"
    if before is not None:
        was = by_statement(_parts(before[0]), before[1] or [])
        for name, group in by_statement([piece for piece in parts if not piece.mark], lines).items():
            _compare(was.get(name, []), group, styles)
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
        said = {"new": "from the added lines: ", "changed": "changed: "}.get(band)
        found.append(f'<div class="kj-part {band}"><span class="vh">{said}</span>' + "\n".join(body) + "</div>"
                     if band else "\n".join(body))
    return "\n".join(found)


def voices(walkthrough, folder):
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


def size(kind, data):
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


def pictures(walkthrough, folder):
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


def inline(text, folder, name):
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


def seconds(step):
    """How long a step stays up when the walkthrough plays: time to read it, and to look"""
    words = len(re.findall(r"\w+", step.title + " " + step.text))
    return round(min(max(2 + words / 4, 5), 14))


def page(walkthrough, outputs, source_name, recordings=None, shown_pictures=None, folder=None, look=None):
    """The page: every step, with the player's styles and script around them

    ``recordings`` is what ``voices`` gives and ``shown_pictures`` what
    ``pictures`` gives: the page holds them itself, so it stays one file.
    With ``folder``, the walkthrough's own, pictures named in the text are
    put inside it too. ``look`` is its theme and its code's colors."""
    import base64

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
    stated = f'<div class="kj-statement">{render(walkthrough.statement)}</div>'
    if "<img" in stated or len(walkthrough.statement.split()) > LONG:
        # a statement that takes much of a window can be folded away, so the steps have the room
        stated = f'<details class="kj-problem" open><summary>The problem</summary>{stated}</details>'
    parts = [
        f'<header class="kj-head"{"" if walkthrough.typing else ' data-typing="off"'}>'
        f'<h1>{html.escape(walkthrough.title)}</h1>{stated}</header>',
        bar([step.title for step in walkthrough.steps]),
    ]
    recordings = recordings or [None] * total
    shown_pictures = shown_pictures or {}
    # each picture is in the page once, as a rule a step's panel takes by its class
    order = list(shown_pictures)
    if order:
        rules = "\n".join(
            f'.kj-pic-{order.index(file) + 1} {{ background-image: '
            f'url("data:{kind};base64,{base64.b64encode(data).decode("ascii")}"); }}'
            for file, (kind, data, _, _) in shown_pictures.items())
        parts.insert(0, f"<style>\n{rules}\n</style>")
    seen = {}  # how far down each picture the steps so far have shown
    before = None  # what the last step with a cell showed, and its cell
    for number, (step, (lines, gone), output, recording) in enumerate(
            zip(walkthrough.steps, _grown(walkthrough), outputs, recordings), 1):
        voice = ""
        if recording:
            # without the script, the browser's own player; with it, the Listen button and Play
            voice = ('<p class="kj-hear"><button type="button" class="kj-listen" aria-pressed="false">'
                     "\u25B6 Listen</button>"
                     f'<audio class="kj-voice" controls preload="metadata" '
                     f'src="data:{recording[0]};base64,{base64.b64encode(recording[1]).decode("ascii")}">'
                     "</audio></p>")
        rows = listing(lines, f"The {'solving cell' if walkthrough.runs else 'code'} at this step", gone)
        out = shown(output, render, lines, before, walkthrough.styles or None) if output else ""
        if output:
            before = (output, lines)
        # what the marks in it mean, for the marks it has
        key = "".join(f'<span class="kj-key {kind}">{says}</span>' for kind, there, says in (
            ("new", ('class="kj-part new"',), "from the added lines"),
            ("changed", ("kj-chg", 'class="kj-part changed"'), "changed by them")) if any(t in out for t in there))
        if not walkthrough.runs:
            out = f"<pre>{html.escape(step.output.rstrip())}</pre>" if step.output else ""
        work = (f'<div class="kj-code"><p class="kj-label">The {"cell" if walkthrough.runs else "code"} so far</p>'
                f'{given}{rows}</div>'
                f'<div class="kj-out"><p class="kj-label">kiloJoule shows{key}</p>'
                f'<div class="kj-out-box">{out or "<p class=kj-nothing>Nothing yet: the cell is empty.</p>"}</div></div>')
        picture = layout = ""
        if not walkthrough.runs:
            work = work.replace("kiloJoule shows", "What it shows")
            if not out:  # the code has the width, or the width the picture leaves it
                work, layout = work[:work.index('<div class="kj-out">')], " only-code"
        if step.picture and step.picture[1] in shown_pictures:
            what, file, upto = step.picture
            _, _, width, height = shown_pictures[file]
            already = seen.get(file, 0)
            seen[file] = max(already, upto)
            # what earlier steps uncovered is paler, beside what this one uncovers. A step that uncovers
            # nothing more (the same picture again, as far down or less) shows it at its full strength
            paler = already if upto > already else 0
            said = html.escape(what or "Picture")
            part = "" if upto >= 100 else f", its top {upto}%"
            picture = (f'<div class="kj-hand"><p class="kj-label">{said}</p>'
                       f'<div class="kj-pic kj-pic-{order.index(file) + 1}" role="img" aria-label="{said}{part}" '
                       f'style="aspect-ratio: {width:g} / {height * upto / 100:g}; '
                       f'--seen: {100 * paler / upto:.4g}%"></div></div>')
            # a step with a picture and no cell yet is the picture alone: a view of a program, or a first sketch
            layout = " with-pic" if lines else " only-pic"
            if not lines:
                work = ""
        parts.append(
            f'<section class="kj-step" data-seconds="{seconds(step)}" '
            f'aria-label="Step {number} of {total}: {html.escape(step.title)}">'
            f'<p class="kj-where"><span class="kj-where-title">{html.escape(walkthrough.title)}</span>'
            f"<span>Step {number} of {total}</span></p>"
            f'<div class="kj-say"><h2>{number}. {html.escape(step.title)}</h2>{voice}{render(step.text)}</div>'
            f'<div class="kj-work{layout}">{picture}{work}</div></section>')
    digest = hashlib.sha256(walkthrough.source.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    return document(walkthrough.title, "\n".join(parts), source_name, digest, look, folder)


def stills(path, count, program):
    """A picture of each step of a built page, all of one size

    Every frame of an animation is as tall as its tallest, so a step past `STILL_TALLEST` has its panels scrolled to
    what it adds, as on the page.
    """
    from PIL import Image, ImageChops

    from concurrent.futures import ThreadPoolExecutor

    def still(number):
        with tempfile.TemporaryDirectory() as folder:
            shot = Path(folder) / "still.png"
            subprocess.run(
                [program, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={folder}/profile",
                 f"--force-device-scale-factor={SCALE}", f"--window-size={STILL_WIDTH},3000",
                 "--virtual-time-budget=15000", f"--screenshot={shot}",
                 f"{path.resolve().as_uri()}?still&tall={STILL_TALLEST}#{number}"],
                check=True, capture_output=True, timeout=300)
            picture = Image.open(shot).convert("RGB")
        box = ImageChops.difference(picture, Image.new("RGB", picture.size, "white")).getbbox()
        if box is None:
            raise WalkthroughError(f"{path.name}: the picture of step {number} is empty")
        return picture.crop((0, 0, picture.width, min(box[3] + round(14 * SCALE), picture.height)))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        pictures = list(pool.map(still, range(1, count + 1)))
    height = max(picture.height for picture in pictures)
    frames = []
    for picture in pictures:
        frame = Image.new("RGB", (picture.width, height), "white")
        frame.paste(picture, (0, 0))
        frames.append(frame)
    return frames


def handout(path, count, program, paper="letter"):
    """A built page as a PDF with a step on each page, printed by the browser; gives its path and a note, if any

    The note says when the PDF hasn't a page for each step: a step taller than the paper runs on."""
    target = path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            [program, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--user-data-dir={folder}/profile", "--virtual-time-budget=20000",
             f"--print-to-pdf={target}", path.resolve().as_uri() + PAPERS[paper]],
            check=True, capture_output=True, timeout=300)
    if not target.is_file() or target.stat().st_size < 1000:
        raise WalkthroughError(f"{path.name}: the browser didn't print it")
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


def animate(frames, times, path):
    """An animated GIF of the stills, each up for its step's time; the last one longer, then around again"""
    from PIL import Image

    colors = [frame.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for frame in frames]
    buffer = io.BytesIO()
    colors[0].save(buffer, "GIF", save_all=True, append_images=colors[1:], loop=0, optimize=True,
                   duration=[1000 * time for time in times[:-1]] + [1500 * times[-1]])
    path.write_bytes(buffer.getvalue())


def build(source, folder, program=None, gif=True, pdf=True, paper="letter", log=print, theme=None):
    """Build one walkthrough's page and, when there's a browser for them, its picture and its PDF"""
    from concurrent.futures import ThreadPoolExecutor

    walkthrough = parse(source.read_text(encoding="utf-8"), source.stem)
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
    folder.mkdir(parents=True, exist_ok=True)
    try:
        shown_name = source.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown_name = source.name
    built = folder / f"{source.stem}.html"
    recordings = voices(walkthrough, source.parent)
    shown_pictures = pictures(walkthrough, source.parent)
    built.write_text(page(walkthrough, outputs, shown_name, recordings, shown_pictures, source.parent, look),
                     encoding="utf-8", newline="\n")
    weight = sum(len(recording[1]) for recording in recordings if recording)
    if weight > HEAVY:
        log(f"{source.stem}: its recordings are {weight / 1e6:.1f} MB, all inside the page. Speech keeps well as "
            "MP3 or M4A at 32 to 48 kbit/s, about 0.3 MB a minute.")
    weight = sum(len(data) for _, data, _, _ in shown_pictures.values())
    if weight > HEAVY:
        log(f"{source.stem}: its pictures are {weight / 1e6:.1f} MB, all inside the page. A picture 1600 pixels "
            "wide is enough for a panel; a photograph keeps well as a JPEG.")
    made = [built]
    if gif and program:
        frames = stills(built, len(walkthrough.steps), program)
        animate(frames, [seconds(step) for step in walkthrough.steps], folder / f"{source.stem}.gif")
        made.append(folder / f"{source.stem}.gif")
    if pdf and program:
        printed, note = handout(built, len(walkthrough.steps), program, paper)
        made.append(printed)
        if note:
            log(note)
    return made


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from build_front_page import browser  # Edge, Chrome or Chromium, wherever it is

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="walkthroughs to build (default: docs/walkthroughs/*.md)")
    parser.add_argument("-o", "--output", type=Path, help="where the results go (default: docs/_static/walkthroughs)")
    parser.add_argument("--no-gif", action="store_true", help="leave out the animated picture")
    parser.add_argument("--no-pdf", action="store_true", help="leave out the PDF")
    parser.add_argument("--paper", choices=sorted(PAPERS), default="letter", help="the PDF's paper (default: letter)")
    parser.add_argument("--theme", help="the page's colors, in place of what the file's front matter names")
    parser.add_argument("--list-themes", action="store_true", help="say which themes come with this")
    parser.add_argument("--browser", help="Edge, Chrome or Chromium, for the animated picture and the PDF")
    args = parser.parse_args()
    if args.list_themes:
        for name, words in themes().items():
            print(f"{name:10} {words}")
        return 0

    wanted = not (args.no_gif and args.no_pdf)
    program = browser(args.browser) if wanted else None
    if wanted and not program:
        print("No Edge or Chrome found: the animated picture and the PDF aren't made (--browser PATH names one).")
    try:
        for source in args.files or sorted(SOURCES.glob("*.md")):
            for made in build(source, args.output or BUILT, program, gif=not args.no_gif,
                              pdf=not args.no_pdf, paper=args.paper, theme=args.theme):
                print(f"{made}  ({made.stat().st_size / 1024:.0f} kB)")
    except WalkthroughError as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
