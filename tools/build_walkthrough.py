"""Build walkthroughs: a solution developed a step at a time, as a page to
step through and as an animated picture

    python tools/build_walkthrough.py [FILE ...] [-o FOLDER] [--no-gif] [--no-pdf]
                                      [--paper letter|a4] [--browser PATH]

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

Each step's cell is run in a kernel of its own, as a notebook run from the
top would give it, and what kiloJoule shows is kept. A step that raises or
warns stops the build. The results are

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

FENCE = re.compile(r"^```+\s*python\b[ \t]*(.*)$")
#: a LaTeX environment, or \[ \], that is the whole of a paragraph
ALONE = re.compile(r"<p>(\\begin\{([a-z]+\*?)\}.*?\\end\{\2\}|\\\[.*?\\\])</p>", re.S)
PLACES = ("setup", "top", "end", "above", "below", "replace")
#: a still's width in the page's own pixels, and how many of the picture's go to one
STILL_WIDTH, SCALE = 960, 1.5
#: how many kernels, or browsers, work at once
WORKERS = 4
#: a step's recording: an image-style link to a sound file, on a line of its own or in the text
VOICE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+\.(mp3|m4a|ogg|oga|opus|wav))>?\s*\)", re.I)
SOUNDS = {"mp3": "audio/mpeg", "m4a": "audio/mp4", "ogg": "audio/ogg", "oga": "audio/ogg",
          "opus": "audio/ogg", "wav": "audio/wav"}
#: past this, a page's recordings are worth making smaller (bytes)
HEAVY = 2_000_000
#: the paper a PDF's pages can be, and what the page is asked for it with
PAPERS = {"letter": "?print", "a4": "?print=a4"}


class WalkthroughError(Exception):
    """Something in a walkthrough's file that can't be built; its message says where"""


@dataclass
class Step:
    title: str
    text: str = ""  # Markdown
    adds: list = field(default_factory=list)  # (place, anchor, code)
    voice: str = ""  # its recording, as the file names it (a path from the file's folder)


@dataclass
class Walkthrough:
    name: str
    title: str
    statement: str  # Markdown
    setup: str  # the first cell's code
    cell: str  # the solving cell's first line
    steps: list
    source: str  # the file's text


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

    title, statement, setup, steps = settings.get("title", ""), [], [], []
    here = statement  # where plain text goes: the statement, then each step's text
    number = 0
    while number < len(lines):
        line = lines[number]
        fence = FENCE.match(line)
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
                                       "mark it 'python setup' if it's the first cell")
            else:
                steps[-1].adds.append((place, anchor.strip(), code))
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
        step.text = re.sub(r"\n{3,}", "\n\n", step.text).strip("\n")
    return Walkthrough(name, title, "\n".join(statement).strip("\n"), "\n\n".join(setup),
                       settings.get("cell", "%%kilojoule --solve"), steps, text)


def stages(walkthrough):
    """The solving cell at each step: a list of its lines as (text, new in this step)"""
    cell, found = [], []
    for number, step in enumerate(walkthrough.steps, 1):
        cell = [(text, False) for text, _ in cell]
        for place, anchor, code in step.adds:
            new = [(text, True) for text in code.split("\n")]
            if place == "top":
                cell[0:0] = new
            elif place == "end":
                cell.extend(new)
            else:
                at = [n for n, (text, _) in enumerate(cell) if text.strip().startswith(anchor)]
                if len(at) != 1:
                    raise WalkthroughError(
                        f"{walkthrough.name}, step {number} ({step.title}): '{place} {anchor}' means "
                        + ("no line of the cell" if not at else f"{len(at)} lines of the cell; give more of the line"))
                start = at[0] + (place == "below")
                cell[start:start + (place == "replace")] = new
        found.append(list(cell))
    return found


def run(walkthrough, cell):
    """What kiloJoule shows for one stage's cell: its outputs, from a kernel of its own"""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    probe = "import kilojoule as _kj\nprint(_kj.__file__)"
    source = walkthrough.cell + "\n" + "\n".join(text for text, _ in cell)
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(c) for c in (probe, walkthrough.setup, source)])
    os.environ["PYTHONPATH"] = str(ROOT)  # the kernel's kiloJoule is this checkout's
    with tempfile.TemporaryDirectory() as folder:
        try:
            NotebookClient(notebook, timeout=300, kernel_name="python3",
                           resources={"metadata": {"path": folder}}).execute()
        except CellExecutionError as error:
            raise WalkthroughError(f"{walkthrough.name}: this cell doesn't run:\n\n{source}\n\n"
                                   f"{str(error)[-600:]}") from None
    where = notebook.cells[0].outputs[0].text.strip()
    if Path(where).resolve().parent.parent != ROOT:
        raise WalkthroughError(f"{walkthrough.name}: ran with the kiloJoule in {where}, not this checkout's")
    for ran in notebook.cells[1:]:
        noise = "".join(o.get("text", "") for o in ran.outputs if o.output_type == "stream" and o.name == "stderr")
        if noise.strip():
            raise WalkthroughError(f"{walkthrough.name}: this cell warns:\n\n{ran.source}\n\n{noise.strip()[:600]}")
    return notebook.cells[2].outputs


def markdown():
    """Markdown to HTML, with its math left as TeX between MathJax's delimiters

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

    convert = MarkdownWithMath(renderer=Renderer(escape=False, exclude_anchor_links=True))

    def render(text):
        # an environment that stands alone comes back as a paragraph: it's an equation, not a line of text
        return ALONE.sub(r'<div class="kj-math">\1</div>', convert.render(text))

    return render


def shown(outputs, render):
    """A cell's outputs as HTML"""
    parts = []
    for output in outputs:
        if output.output_type == "stream":
            parts.append(f"<pre>{html.escape(output.text.rstrip())}</pre>")
            continue
        data = output.data
        if "text/markdown" in data:
            parts.append(render(data["text/markdown"]))
        elif "text/html" in data:
            parts.append(re.sub(r"\$([^$\n]+)\$", r"\\(\1\\)", data["text/html"]))
        elif "image/png" in data:
            parts.append(f'<img src="data:image/png;base64,{data["image/png"].strip()}" alt="">')
        elif data.get("text/plain", "").strip():
            parts.append(f"<pre>{html.escape(data['text/plain'].rstrip())}</pre>")
    return "\n".join(parts)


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


def seconds(step):
    """How long a step stays up when the walkthrough plays: time to read it, and to look"""
    words = len(re.findall(r"\w+", step.title + " " + step.text))
    return round(min(max(2 + words / 4, 5), 14))


def page(walkthrough, outputs, source_name, recordings=None):
    """The page: every step, with the player's styles and script around them

    ``recordings`` is what ``voices`` gives: the page holds each step's
    recording itself, so it stays one file."""
    import base64

    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer

    render = markdown()
    formatter = HtmlFormatter(nowrap=True, style="default")
    lexer = PythonLexer()

    def code(text):
        # a line too long for its panel wraps after an opening parenthesis, not inside a name
        marked = highlight(text, lexer, formatter).rstrip("\n")
        return re.sub(r'(<span class="p">\(</span>)', r"\1<wbr>", marked) or " "

    def listing(lines, label):
        rows = "".join(
            f'<span class="ln{" new" if new else ""}">'
            + ('<span class="vh">added: </span>' if new else "") + f"{code(text)}</span>"
            for text, new in lines)
        return f'<pre aria-label="{html.escape(label)}">{rows}</pre>'

    total = len(walkthrough.steps)
    given = ""
    if walkthrough.setup:
        count = len(walkthrough.setup.split("\n"))
        given = (f'<details class="kj-given"><summary>The cell before it: the givens ({count} lines)</summary>'
                 + listing([(text, False) for text in walkthrough.setup.split("\n")], "The first cell") + "</details>")
    dots = "".join(
        f'<button type="button" class="kj-dot" aria-label="Step {n}: {html.escape(step.title)}" '
        f'title="{n}. {html.escape(step.title)}"></button>'
        for n, step in enumerate(walkthrough.steps, 1))
    parts = [
        f'<header class="kj-head"><h1>{html.escape(walkthrough.title)}</h1>'
        f'<div class="kj-statement">{render(walkthrough.statement)}</div></header>',
        '<nav class="kj-bar" aria-label="Steps">'
        '<button type="button" class="kj-move" id="kj-back">\u25C0 Back</button>'
        f'<span id="kj-counter" aria-live="polite">Step 1 of {total}</span>'
        f'<span class="kj-dots">{dots}</span>'
        '<button type="button" class="kj-move" id="kj-play" aria-pressed="false">\u25B6 Play</button>'
        '<button type="button" class="kj-move" id="kj-next">Next \u25B6</button>'
        "</nav>",
    ]
    recordings = recordings or [None] * total
    for number, (step, cell, output, recording) in enumerate(
            zip(walkthrough.steps, stages(walkthrough), outputs, recordings), 1):
        voice = ""
        if recording:
            # without the script, the browser's own player; with it, the Listen button and Play
            voice = ('<p class="kj-hear"><button type="button" class="kj-listen" aria-pressed="false">'
                     "\u25B6 Listen</button>"
                     f'<audio class="kj-voice" controls preload="metadata" '
                     f'src="data:{recording[0]};base64,{base64.b64encode(recording[1]).decode("ascii")}">'
                     "</audio></p>")
        lines = [(walkthrough.cell, False), *cell]
        rows = listing(lines, "The solving cell at this step").replace(
            '<span class="ln">', '<span class="ln magic">', 1)
        out = shown(output, render) if output else ""
        parts.append(
            f'<section class="kj-step" data-seconds="{seconds(step)}" '
            f'aria-label="Step {number} of {total}: {html.escape(step.title)}">'
            f'<p class="kj-where"><span class="kj-where-title">{html.escape(walkthrough.title)}</span>'
            f"<span>Step {number} of {total}</span></p>"
            f'<div class="kj-say"><h2>{number}. {html.escape(step.title)}</h2>{voice}{render(step.text)}</div>'
            '<div class="kj-work">'
            f'<div class="kj-code"><p class="kj-label">The cell so far</p>{given}{rows}</div>'
            '<div class="kj-out"><p class="kj-label">kiloJoule shows</p>'
            f'<div class="kj-out-box">{out or "<p class=kj-nothing>Nothing yet: the cell is empty.</p>"}</div></div>'
            "</div></section>")
    values = {
        "SOURCE": html.escape(source_name),
        "HASH": hashlib.sha256(walkthrough.source.replace("\r\n", "\n").encode("utf-8")).hexdigest(),
        "TITLE": html.escape(walkthrough.title),
        "PYGMENTS": "\n".join(rule for rule in formatter.get_style_defs(".kj-code").split("\n")
                              if rule.startswith(".kj-code .") and not rule.startswith(".kj-code .hll")),
        "MATHJAX": MATHJAX,
        "APP": "\n".join(parts),
    }
    return re.sub(r"%%(\w+)%%", lambda match: values[match.group(1)], PLAYER.read_text(encoding="utf-8"))


def stills(path, count, program):
    """A picture of each step of a built page, all of one size"""
    from PIL import Image, ImageChops

    from concurrent.futures import ThreadPoolExecutor

    def still(number):
        with tempfile.TemporaryDirectory() as folder:
            shot = Path(folder) / "still.png"
            subprocess.run(
                [program, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={folder}/profile",
                 f"--force-device-scale-factor={SCALE}", f"--window-size={STILL_WIDTH},3000",
                 "--virtual-time-budget=15000", f"--screenshot={shot}", f"{path.resolve().as_uri()}?still#{number}"],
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


def build(source, folder, program=None, gif=True, pdf=True, paper="letter", log=print):
    """Build one walkthrough's page and, when there's a browser for them, its picture and its PDF"""
    from concurrent.futures import ThreadPoolExecutor

    walkthrough = parse(source.read_text(encoding="utf-8"), source.stem)
    cells = stages(walkthrough)
    # each different cell is run once, in a kernel of its own, a few at a time;
    # a step that adds nothing shows what the one before it does
    distinct = {tuple(line for line, _ in cell): cell for cell in cells if cell}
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
    built.write_text(page(walkthrough, outputs, shown_name, recordings), encoding="utf-8", newline="\n")
    weight = sum(len(recording[1]) for recording in recordings if recording)
    if weight > HEAVY:
        log(f"{source.stem}: its recordings are {weight / 1e6:.1f} MB, all inside the page. Speech keeps well as "
            "MP3 or M4A at 32 to 48 kbit/s, about 0.3 MB a minute.")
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
    parser.add_argument("--browser", help="Edge, Chrome or Chromium, for the animated picture and the PDF")
    args = parser.parse_args()

    wanted = not (args.no_gif and args.no_pdf)
    program = browser(args.browser) if wanted else None
    if wanted and not program:
        print("No Edge or Chrome found: the animated picture and the PDF aren't made (--browser PATH names one).")
    try:
        for source in args.files or sorted(SOURCES.glob("*.md")):
            for made in build(source, args.output or BUILT, program, gif=not args.no_gif,
                              pdf=not args.no_pdf, paper=args.paper):
                print(f"{made}  ({made.stat().st_size / 1024:.0f} kB)")
    except WalkthroughError as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
