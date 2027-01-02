"""Record narration for a walkthrough or for a deck of slides: step through it
in a browser and record each step, or slide, while it's on the screen

    python tools/record_narration.py FILE [-o FOLDER] [--port N] [--no-browser]

FILE is a walkthrough's Markdown file or its notebook (docs/walkthroughs.md),
or a deck of slides as a PDF, whatever made it. It opens a page in the browser with the
walkthrough or the slides and, above, a recorder: Record, Pause, Stop,
Play, Start over, and a timeline of the take. The take is for the step or
slide that's showing. Every take is saved when it's stopped and cleaned at
once (tools/voice_cleanup.py: filtered, its noise turned down, cut to the
speech, brought to one loudness), and Play plays it cleaned. The timeline
shows the part kept; its ends can be dragged when the cut isn't right.

**Save and build** then writes each recording as a clip (MP3 with the
``soundfile`` package, a tenth the size of the WAV written without it) and

- for a walkthrough ``NAME.md``: puts the clips in ``NAME/``, names each in
  its step, ``![narration](NAME/its-key.mp3)``, and builds the page again;
- for a walkthrough in a notebook ``NAME.ipynb``: puts the clips in
  ``NAME-narration/``, each named for its step's title, and builds the page
  again. Nothing is written to the notebook. The text to read is what the
  step's markers give as its ``script``, in the page's notes;
- for a deck ``NAME.pdf``: puts the clips in ``NAME.narration/``, with a
  list of which slide each belongs to (``narration.json``), and builds
  ``NAME - narrated.html``: the slides as a page that plays, one file.

A deck can have a script, ``NAME.narration/script.md``: a ``## `` heading
for each slide, in the slides' order, and under each what's said with the
slide. It's shown under the slide, to read while recording, and it's the
slide's captions in the page that plays. A walkthrough's script is its
steps' own text.

A recording belongs to its step or slide, not to a place in the order, so
the recorder can be opened again later for one clip, and the walkthrough or
deck can change in between:

- a step's recording is the one its ``![narration](...)`` line names, so it
  goes where the step goes, whatever is added, removed or moved around it,
  and however its heading and text are edited;
- a notebook step's recording has the step's title for its name, so it goes
  where the step goes. When the title changes, the recording has lost its
  place (below);
- a slide's recording is found again by the slide's words (or, for a slide
  with none, its picture): the slide most like the one that was recorded,
  wherever it now is. An edited slide keeps its recording; a new slide has
  none; a removed slide's recording is kept, unattached.
- a step or slide that has changed since its recording says so, to be
  played and either kept or recorded again; a recording that has lost its
  place can be given to the step or slide that's showing.

The takes as recorded are kept in a ``takes`` folder beside the clips,
which git is told to leave out, so a clip can be cut another way later
without recording it again.

Nothing leaves the computer: the page talks only to this program, at
127.0.0.1. It needs what kiloJoule needs, Edge, Chrome or Firefox, and for
a deck the ``pypdfium2`` package, which reads the PDF.
"""

import argparse
import hashlib
import io
import json
import re
import secrets
import shutil
import sys
import tempfile
import threading
import webbrowser
from dataclasses import dataclass
from difflib import SequenceMatcher
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_walkthrough as builder  # noqa: E402
import voice_cleanup  # noqa: E402

PAGE = Path(__file__).with_name("narration_recorder.html")
PORT = 8713  # the same each time, so the browser remembers that the microphone is allowed
#: the timeline's picture of a take: this many loudest-sample values, end to end
PEAKS = 1200
#: the longest take sent in one piece (bytes): half an hour at 48 kHz
MOST = 180_000_000
#: a slide's picture in the page, in pixels across
WIDTH = 1600
#: how alike a slide's words must be to a recorded slide's to be taken for it, of 1
ALIKE = 0.65


class RecorderError(Exception):
    """Something the recorder can't do; its message says what, for the page to show"""


@dataclass
class Item:
    """A step or a slide: what a recording is of"""

    key: str  # what its take and its clip are filed under; it stays when the order or the title changes
    title: str
    text: str  # what it says, to tell when that has changed since it was recorded
    clip: str = ""  # the recording it has already: a path from the source's ``base`` folder


def slug(title):
    """A heading as a file's name"""
    return re.sub(r"[^a-z0-9]+", "-", title.lower().replace("'", "")).strip("-")[:48].strip("-") or "step"


def unused(name, used):
    """A name that isn't one of ``used``: itself, or with a number after it; and it's added to them"""
    found, count = name, 2
    while found in used:
        found, count = f"{name}-{count}", count + 1
    used.add(found)
    return found


def keys(walkthrough):
    """A key for each step of a walkthrough

    A step that names a recording has the recording's name, so the two stay
    together when the heading changes; a step without has its heading's."""
    used, found = set(), [None] * len(walkthrough.steps)
    for at, step in enumerate(walkthrough.steps):
        name = Path(step.voice).stem if step.voice else ""
        if name and name not in used:
            used.add(name)
            found[at] = name
    for at, step in enumerate(walkthrough.steps):
        if found[at] is None:
            found[at] = unused(slug(step.title), used)
    return found


def narrate(text, clips):
    """A walkthrough's file with a recording named in each step of ``clips`` ({step number: path})

    A step that names a recording already has the name changed; one that
    doesn't gets a line under its heading. The rest of the file is as it was."""
    ending = "\r\n" if "\r\n" in text else "\n"
    lines = text.replace("\r\n", "\n").split("\n")
    heads, fenced = [], False
    start = 0
    if lines and lines[0].strip() == "---" and "---" in lines[1:]:
        start = lines.index("---", 1) + 1
    for at in range(start, len(lines)):
        if fenced:
            fenced = not lines[at].startswith("```")
        elif builder.FENCE.match(lines[at]):
            fenced = True
        elif lines[at].startswith("## "):
            heads.append(at)
    heads.append(len(lines))
    for number in sorted(clips, reverse=True):  # from the last, so a line put in moves no step above it
        if not 1 <= number <= len(heads) - 1:
            raise RecorderError(f"the file has no step {number}")
        link = f"![narration]({quote(clips[number], safe='/')})"
        first, last = heads[number - 1], heads[number]
        fenced = False
        for at in range(first + 1, last):
            if fenced:
                fenced = not lines[at].startswith("```")
            elif builder.FENCE.match(lines[at]):
                fenced = True
            elif builder.VOICE.search(lines[at]):
                lines[at] = builder.VOICE.sub(lambda _: link, lines[at], count=1)
                break
        else:
            lines[first + 1:first + 1] = ["", link]
    return ending.join(lines)


def source_hash(text):
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def words(text):
    """A slide's words as they're compared: one space between them, and no 'page 3 of 12'"""
    return " ".join(re.sub(r"\b\d+\s*/\s*\d+\b", " ", text).split())


def alike(old, new):
    """How alike two slides are, 0 to 1: by their words, or without words by their pictures"""
    a, b = old.get("text", ""), new.get("text", "")
    if len(a) >= 12 or len(b) >= 12:
        if a == b:
            return 1.0
        # by whole words, in their order: letters alone make any two sentences look alike
        both = SequenceMatcher(None, a.split(), b.split(), autojunk=False)
        if both.real_quick_ratio() < ALIKE or both.quick_ratio() < ALIKE:
            return 0.0
        return both.ratio()
    a, b = old.get("thumb", ""), new.get("thumb", "")
    if not a or len(a) != len(b):
        return 0.0
    apart = sum(abs(x - y) for x, y in zip(bytes.fromhex(a), bytes.fromhex(b))) / (len(a) // 2)
    return 1.0 if apart <= 4 else 0.0  # the same picture, or it isn't known to be the same slide


def match(recorded, slides):
    """Which slide each recorded slide now is: {its place in ``recorded``: its place in ``slides``}

    Each is a dict with ``text`` and ``thumb``, and for a recorded one the
    ``page`` it was. The most alike are paired first, each slide once; of
    two as alike, the one nearer where it was. A recorded slide like none
    of them isn't in the answer: its slide has gone."""
    scores = []
    for at, old in enumerate(recorded):
        for to, new in enumerate(slides):
            score = alike(old, new)
            if score >= ALIKE:
                scores.append((-score, abs(old.get("page", at + 1) - (to + 1)), at, to))
    found, taken = {}, set()
    for _, _, at, to in sorted(scores):
        if at not in found and to not in taken:
            found[at] = to
            taken.add(to)
    return found


def _fewer(picture):
    """A slide's picture in 256 colors, a third the size, when that can't be seen: type, lines and
    flat colors. A photograph, or shading, is left with all its colors."""
    import numpy as np
    from PIL import Image

    few = picture.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    apart = np.abs(np.asarray(picture, dtype=np.int16) - np.asarray(few.convert("RGB"), dtype=np.int16))
    return few if apart.mean() < 4 and apart.max() <= 32 else picture


#: in a deck's page, a slide is no taller than the window: it's seen whole, as it is when shown.
#: Not in a frame that fits itself to its page, where the two would each wait on the other; the
#: recorder asks for it in its own frame, whose height is set. What's said with a slide, its
#: script, is under the slide, where captions are, with room left for a few lines of it.
FIT = """<style>
.kj-work.only-pic .kj-label { display: none; }
.fit .kj-work.only-pic .kj-pic { width: min(100%%, calc((100vh - %dpx) * %.5f)); margin: 0 auto; }
.kj-step { display: flex; flex-direction: column; }
.kj-where { order: -1; }
.kj-say { display: contents; }
.kj-work { order: 1; margin-top: 4px; }
.kj-say > :not(h2):not(.kj-hear) { order: 2; width: 100%%; max-width: 64em; margin: 10px auto 0; font-size: 1.06rem; }
.kj-step.speaking .kj-say { border-left: 0; padding-left: 0; }
.kj-step.speaking .kj-say > :not(h2):not(.kj-hear) { padding-left: 10px; border-left: 4px solid var(--mark); }
</style>
<script>document.documentElement.dataset.kjSlides = "1";</script>
</head>"""
#: the height a deck's page keeps for what isn't the slide: its title and buttons, and with a script, some lines of it
AROUND, AROUND_SCRIPT = 210, 350
#: a deck's script, in its ``.narration`` folder
SCRIPT = "script.md"


def script(text):
    """What a deck's script says with each slide: the text under each ``## `` heading, in order

    The headings are for whoever reads the file; the first is the first
    slide's, whatever it says. Front matter, and what comes before the
    first heading, isn't any slide's."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[0].strip() == "---" and "---" in lines[1:]:
        lines = lines[lines.index("---", 1) + 1:]
    found, fenced = [], False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
        if line.startswith("## ") and not fenced:
            found.append([])
        elif found:
            found[-1].append(line)
    return ["\n".join(said).strip("\n") for said in found]


class Lesson:
    """A walkthrough's Markdown file as what's recorded: its steps"""

    noun = "step"

    def __init__(self, path, output=None):
        self.path = Path(path).resolve()
        self.name = self.path.stem
        self.base = self.path.parent  # what a clip's name is a path from
        self.folder = self.base / self.name
        if output is None:  # the docs' own walkthroughs build where the docs look; another, beside its file
            output = builder.BUILT if self.base == builder.SOURCES else self.base
        self.output = Path(output)
        self.walkthrough = None

    def text(self):
        return self.path.read_bytes().decode("utf-8")

    def load(self):
        self.walkthrough = builder.parse(self.text(), self.name)
        self.title = self.walkthrough.title
        return [Item(key, step.title, f"{step.title}\n{step.text}",
                     step.voice if step.voice and (self.base / step.voice).is_file() else "")
                for key, step in zip(keys(self.walkthrough), self.walkthrough.steps)]

    def clip_name(self, number, key, kind):
        named = self.walkthrough.steps[number - 1].voice
        if named and named.lower().endswith(f".{kind}") and Path(named).stem == key:
            return named
        return f"{self.name}/{key}.{kind}"

    def keep(self, number, item):
        pass  # a step's take is found by its key; the file says the rest

    def record(self, clips, items=None):
        """Name each clip in its step: ``clips`` is {step number: path}"""
        text = self.text()
        changed = narrate(text, clips)
        if changed != text:
            self.path.write_bytes(changed.encode("utf-8"))

    def lost(self):
        return []  # a step's clip is named in the step: it can't lose it

    def built(self):
        """The built page, if it's of the file as it is now"""
        page = self.output / f"{self.name}.html"
        if page.is_file() and f'content="{source_hash(self.text())}"' in page.read_text(encoding="utf-8")[:2000]:
            return page
        return None

    def build(self, folder):
        return builder.build(self.path, Path(folder), None, gif=False, pdf=False, log=lambda _: None)[0]

    def wait(self):
        return "a minute or two"


class Notebook:
    """A notebook whose markers make it a walkthrough, as what's recorded: its steps

    What's read aloud is each step's script, and with none, its text."""

    noun = "step"

    def __init__(self, path, output=None):
        from kilojoule import walkthrough
        from kilojoule.walkthrough import _notebook

        self.reader = _notebook
        self.path = Path(path).resolve()
        self.name = self.path.stem
        self.base = self.path.parent
        self.folder = _notebook.clips_folder(self.path)
        self.page = walkthrough.output_path(self.path, output)
        self.output = self.page.parent
        self.lesson = None

    def load(self):
        lesson = self.lesson = self.reader.read(self.path)
        for words in lesson.texts:  # one with values in it is told apart by how it's written: nothing is run for it
            if words.words is None:
                words.words = words.source
        self.reader.finish(lesson)
        self.title = lesson.title
        return [Item(key, step.title,
                     "\n".join([step.title, *(stage.script or stage.text for stage in step.stages)]), self._clip(key))
                for key, step in zip(self.reader.clip_names(lesson.steps), lesson.steps)]

    def _clip(self, key):
        found = next((path for kind in builder.SOUNDS if (path := self.folder / f"{key}.{kind}").is_file()), None)
        return found.relative_to(self.base).as_posix() if found else ""

    def clip_name(self, number, key, kind):
        return f"{self.folder.name}/{key}.{kind}"

    def keep(self, number, item):
        pass  # a step's take and its clip are found by its title

    def record(self, clips, items=None):
        """Take away an earlier recording of a step in another format: the new one is in its place"""
        for name in clips.values():
            path = self.base / name
            for kind in builder.SOUNDS:
                if path.with_suffix(f".{kind}") != path:
                    path.with_suffix(f".{kind}").unlink(missing_ok=True)

    def lost(self):
        """Recordings that no step has the title of now: [(key, title)]"""
        here = set(self.reader.clip_names(self.lesson.steps))
        return [(path.stem, "") for path in sorted(self.folder.glob("*"))
                if path.suffix[1:].lower() in builder.SOUNDS and path.stem not in here]

    def give(self, number, key):
        """A recording that lost its step is this step's from now on"""
        path = next(path for path in self.folder.glob(f"{key}.*") if path.suffix[1:].lower() in builder.SOUNDS)
        path.replace(path.with_stem(self.reader.clip_names(self.lesson.steps)[number - 1]))

    def built(self):
        """The built page, if it's of the notebook as it is now"""
        if self.page.is_file() and f'content="{builder.digest(self.lesson.source)}"' in self.page.read_text(encoding="utf-8")[:2000]:
            return self.page
        return None

    def build(self, folder):
        return self.reader.build(self.path, Path(folder), None, pdf=False, log=lambda _: None, name=self.page.stem)[0]

    def wait(self):
        return "a minute or two"


class Deck:
    """A deck of slides, as a PDF, as what's recorded: its pages

    Which recording is which slide's is kept in ``NAME.narration/narration.json``,
    with each recorded slide's words, by which it's found again in a deck
    that has changed."""

    noun = "slide"

    def __init__(self, path, output=None):
        self.path = Path(path).resolve()
        self.name = self.title = self.path.stem
        self.base = self.folder = self.path.parent / f"{self.name}.narration"
        self.output = Path(output) if output else self.path.parent
        self.entries, self.pages, self.at, self.seen = [], [], {}, None
        self.said = []  # what's said with each slide, where the deck has a script

    def _slides(self):
        """The deck's pages, each its title, words and picture; read again only when the file has changed"""
        stamp = (self.path.stat().st_mtime_ns, self.path.stat().st_size)
        if stamp == self.seen:
            return self.pages
        try:
            import pypdfium2
        except ImportError:
            raise RecorderError("reading a deck's PDF needs the pypdfium2 package (pip install pypdfium2)") from None
        pages = []
        deck = pypdfium2.PdfDocument(self.path)
        try:
            for number in range(len(deck)):
                page = deck[number]
                wide, _ = page.get_size()
                reader = page.get_textpage()
                said = reader.get_text_range()
                reader.close()
                picture = page.render(scale=WIDTH / wide).to_pil().convert("RGB")
                page.close()
                held = io.BytesIO()
                _fewer(picture).save(held, "PNG")
                first = next((line.strip() for line in said.splitlines() if line.strip()), "")
                pages.append({"title": first[:80] or f"Slide {number + 1}", "text": words(said),
                              "thumb": picture.convert("L").resize((32, 18)).tobytes().hex(),
                              "png": held.getvalue(), "size": picture.size})
        finally:
            deck.close()
        if not pages:
            raise RecorderError(f"{self.path.name} has no pages")
        self.pages, self.seen = pages, stamp
        return pages

    def _read(self):
        try:
            kept = json.loads((self.folder / "narration.json").read_text(encoding="utf-8"))
            return [dict(entry) for entry in kept.get("slides", []) if entry.get("key")]
        except (OSError, ValueError, AttributeError):
            return []

    def _write(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        kept = {"deck": self.path.name, "slides": self.entries}
        (self.folder / "narration.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n",
                                                    encoding="utf-8", newline="\n")

    def _has(self, entry):
        """An entry is worth keeping while it has a clip or a take"""
        return bool(entry.get("clip") and (self.folder / entry["clip"]).is_file()) \
            or (self.folder / "takes" / f"{entry['key']}.wav").is_file()

    def script(self):
        """What's said with each slide, in the slides' order, from the deck's script; [] without one"""
        try:
            found = script((self.folder / SCRIPT).read_text(encoding="utf-8"))
        except OSError:
            return []
        return found[:len(self.pages)] + [""] * (len(self.pages) - len(found))

    def load(self):
        pages = self._slides()
        self.said = self.script()
        entries = self._read()
        before = json.dumps(entries)
        entries = [entry for entry in entries if self._has(entry)]
        found = match(entries, pages)
        self.at = {to: at for at, to in found.items()}  # a page's entry
        used = {entry["key"] for entry in entries}
        items = []
        for to, page in enumerate(pages):
            if to in self.at:
                entry = entries[self.at[to]]
                entry.update(title=page["title"], text=page["text"], thumb=page["thumb"], page=to + 1)
                clip = entry.get("clip", "")
                items.append(Item(entry["key"], page["title"], self._told(to),
                                  clip if clip and (self.folder / clip).is_file() else ""))
            else:
                items.append(Item(unused(slug(page["title"]), used), page["title"], self._told(to)))
        self.entries = entries
        if json.dumps(entries) != before:
            self._write()
        return items

    def _told(self, at):
        """What a slide says and what's said with it: a recording is of both, and is out of date when either changes"""
        said = self.said[at] if at < len(self.said) else ""
        return self.pages[at]["text"] + (f"\n{said}" if said else "")

    def clip_name(self, number, key, kind):
        return f"{key}.{kind}"

    def _entry(self, number, item):
        """A slide's entry, made if it has none"""
        if number - 1 not in self.at:
            page = self.pages[number - 1]
            self.entries.append({"key": item.key, "title": page["title"], "page": number, "clip": "",
                                 "text": page["text"], "thumb": page["thumb"]})
            self.at[number - 1] = len(self.entries) - 1
        return self.entries[self.at[number - 1]]

    def keep(self, number, item):
        """A slide has a take: its key and its words are written down, to find it by"""
        self._entry(number, item)
        self._write()

    def record(self, clips, items):
        for number, clip in clips.items():
            self._entry(number, items[number - 1])["clip"] = clip
        self._write()

    def lost(self):
        """Recordings whose slide isn't in the deck now: [(key, title)]"""
        placed = set(self.at.values())
        return [(entry["key"], entry.get("title", "")) for at, entry in enumerate(self.entries) if at not in placed]

    def give(self, number, key):
        """A recording that lost its slide is this slide's from now on"""
        entry = next(entry for entry in self.entries if entry["key"] == key)
        page = self.pages[number - 1]
        entry.update(title=page["title"], text=page["text"], thumb=page["thumb"], page=number)
        self._write()

    def built(self):
        return None  # drawn from the PDF each time: it's quick

    def build(self, folder, items=None):
        """The deck as a page that plays: each slide a step that is its picture, with its recording"""
        items = items if items is not None else self.load()
        pictures, steps, recordings = {}, [], []
        for number, (page, item) in enumerate(zip(self.pages, items), 1):
            pictures[f"slide-{number}"] = ("image/png", page["png"], *page["size"])
            said = self.said[number - 1] if number <= len(self.said) else ""
            steps.append(builder.Step(page["title"], said, picture=(f"Slide {number}", f"slide-{number}", 100)))
            clip = self.folder / item.clip if item.clip else None
            recordings.append((builder.SOUNDS[clip.suffix[1:].lower()], clip.read_bytes()) if clip else None)
        made = hashlib.sha256(self.path.read_bytes())
        for recording in recordings:
            made.update(recording[1] if recording else b"-")
        made.update("\n\n".join(self.said).encode("utf-8"))
        deck = builder.Walkthrough(self.name, self.title, "", "", "", steps, made.hexdigest())
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        page = folder / f"{self.name} - narrated.html"
        made = builder.page(deck, [None] * len(steps), self.path.name, recordings, pictures)
        wide, tall = self.pages[0]["size"]
        around = AROUND_SCRIPT if any(self.said) else AROUND
        page.write_text(made.replace("</head>", FIT % (around, wide / tall), 1), encoding="utf-8", newline="\n")
        return page

    def wait(self):
        return "a few seconds"


def source(path, output=None):
    """What a file is to the recorder: a walkthrough, or a deck"""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return Deck(path, output)
    if path.suffix.lower() in (".md", ".markdown"):
        return Lesson(path, output)
    if path.suffix.lower() == ".ipynb":
        return Notebook(path, output)
    raise RecorderError(f"{path.name}: a walkthrough's .md or .ipynb file, or a deck's .pdf, is what's recorded")


class Session:
    """A walkthrough or a deck being recorded: its steps or slides, their takes, and what's been written"""

    def __init__(self, path, output=None, settings=None, log=print):
        self.source = path if isinstance(path, (Lesson, Deck)) else source(path, output)
        self.settings = settings or voice_cleanup.Settings()
        self.log = log
        self.lock = threading.RLock()
        self.takes = self.source.folder / "takes"
        self.cleaned = {}  # a key: (the cleaned take, its preview as a WAV file, the timeline's peaks)
        self.memory = self._memory()
        self.page = None  # the built page the recorder shows
        self.scratch = None
        self.items = []
        self.reload()

    @property
    def output(self):
        return self.source.output

    def reload(self):
        """Read the walkthrough or the deck again, as it is now, and find each step's or slide's take"""
        self.items = self.source.load()
        here = {item.key for item in self.items}
        for key in list(self.cleaned):
            if key not in here:
                del self.cleaned[key]
        for item in self.items:
            if item.key not in self.cleaned and self._raw(item.key).is_file():
                try:
                    self._clean(item.key)
                except ValueError as error:
                    self.log(f"{self._raw(item.key)}: {error}")

    # -- files

    def _raw(self, key):
        return self.takes / f"{key}.wav"

    def _memory(self):
        """What's remembered between runs: parts chosen by hand, which takes are written as clips,
        what each step or slide said when it was recorded, and its title then"""
        try:
            kept = json.loads((self.takes / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
        return {name: dict(kept.get(name, {})) for name in ("keep", "written", "said", "titles")}

    def _remember(self):
        self.takes.mkdir(parents=True, exist_ok=True)
        ignore = self.takes / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# takes as recorded: large, and the clips beside this folder are what's used\n*\n",
                              encoding="utf-8", newline="\n")
        (self.takes / "session.json").write_text(json.dumps(self.memory, indent=1), encoding="utf-8", newline="\n")

    # -- takes

    def _clean(self, key):
        import numpy as np

        samples, rate = voice_cleanup.read(self._raw(key))
        keep = self.memory["keep"].get(key)
        cleaned = voice_cleanup.clean(samples, rate, self.settings, keep=tuple(keep) if keep else None)
        size = np.abs(samples)
        count = min(PEAKS, max(len(size), 1))
        edges = np.linspace(0, len(size), count + 1).astype(int)
        peaks = [round(float(size[a:b].max()) if b > a else 0.0, 3) for a, b in zip(edges[:-1], edges[1:])]
        self.cleaned[key] = (cleaned, voice_cleanup.wav(cleaned.samples, cleaned.rate), peaks)

    def _signature(self, key):
        """What a clip is made from: the take, the part kept, and how it's cleaned"""
        made = hashlib.sha1(self._raw(key).read_bytes())
        made.update(repr((self.memory["keep"].get(key), self.settings, voice_cleanup.kinds()[0])).encode())
        return made.hexdigest()

    def _item(self, number):
        if not 1 <= number <= len(self.items):
            raise RecorderError(f"there is no {self.source.noun} {number}")
        return self.items[number - 1]

    @staticmethod
    def _said(item):
        return hashlib.sha1(item.text.encode("utf-8")).hexdigest()[:16]

    def take(self, number, data):
        """A new take, as a WAV file's bytes: saved, cleaned; the one before is kept as its .previous"""
        with self.lock:
            item = self._item(number)
            try:
                voice_cleanup.read(data)
            except ValueError as error:
                raise RecorderError(f"the take can't be read: {error}") from None
            self.takes.mkdir(parents=True, exist_ok=True)
            raw = self._raw(item.key)
            if raw.is_file():
                raw.replace(raw.with_suffix(".previous.wav"))
            raw.write_bytes(data)
            self.memory["keep"].pop(item.key, None)
            self.memory["said"][item.key] = self._said(item)
            self.memory["titles"][item.key] = item.title
            self._remember()
            self.source.keep(number, item)
            self._clean(item.key)
            return self.state()["steps"][number - 1]

    def trim(self, number, keep=None):
        """Keep the part of a take between two times (seconds), or the part found when ``keep`` is None"""
        with self.lock:
            item = self._item(number)
            if item.key not in self.cleaned:
                raise RecorderError(f"{self.source.noun} {number} has no take")
            if keep is None:
                self.memory["keep"].pop(item.key, None)
            else:
                start, end = sorted(float(value) for value in keep)
                if end - start < 0.1:
                    raise RecorderError("the part kept would be shorter than a tenth of a second")
                self.memory["keep"][item.key] = [round(start, 3), round(end, 3)]
            self._remember()
            self._clean(item.key)
            return self.state()["steps"][number - 1]

    def fits(self, number):
        """A step or slide that changed since its recording is said to go with it still"""
        with self.lock:
            item = self._item(number)
            self.memory["said"][item.key] = self._said(item)
            self._remember()
            return self.state()["steps"][number - 1]

    def lost(self):
        """Recordings that belong to no step or slide now: [(key, title)]"""
        here = {item.key for item in self.items}
        found = dict(self.source.lost())
        if self.takes.is_dir():
            for raw in sorted(self.takes.glob("*.wav")):
                if not raw.name.endswith(".previous.wav") and raw.stem not in here:
                    found.setdefault(raw.stem, "")
        return [(key, title or self.memory["titles"].get(key, "") or key) for key, title in found.items()]

    def give(self, number, key):
        """A recording that lost its step or slide is this one's from now on"""
        with self.lock:
            item = self._item(number)
            if key not in dict(self.lost()):
                raise RecorderError("that recording isn't one that has lost its place")
            if item.key in self.cleaned or item.clip:
                raise RecorderError(f"{self.source.noun} {number} has a recording already")
            if isinstance(self.source, Deck) and key in dict(self.source.lost()):
                self.source.give(number, key)  # the slide takes the recording's key, and so its take and clip
                now = key
            else:  # a take, or a clip named for its step: it's filed under the step's key
                if key in dict(self.source.lost()):
                    self.source.give(number, key)
                if self._raw(key).is_file():
                    self._raw(key).replace(self._raw(item.key))
                for name in ("keep", "written"):
                    if key in self.memory[name]:
                        self.memory[name][item.key] = self.memory[name].pop(key)
                now = item.key
                self.source.keep(number, item)
            self.memory["said"][now] = self._said(item)
            self.memory["titles"][now] = item.title
            self._remember()
            self.reload()
            return self.state()

    def state(self):
        """What the page shows: every step or slide, its take if it has one, and whether its clip is written"""
        with self.lock:
            steps = []
            for number, item in enumerate(self.items, 1):
                take = None
                if item.key in self.cleaned:
                    cleaned, _, peaks = self.cleaned[item.key]
                    signature = self._signature(item.key)
                    take = {"length": round(cleaned.length, 3), "start": round(cleaned.start, 3),
                            "end": round(cleaned.end, 3), "found": [round(value, 3) for value in cleaned.found],
                            "manual": cleaned.manual, "seconds": round(cleaned.seconds, 3),
                            "notes": cleaned.notes, "peaks": peaks, "version": signature[:12],
                            "written": self.memory["written"].get(item.key) == signature and bool(item.clip)}
                said = self.memory["said"].get(item.key)
                steps.append({"number": number, "title": item.title, "name": item.key, "take": take,
                              "clip": item.clip,
                              "changed": bool(said and (take or item.clip) and said != self._said(item))})
            return {"title": self.source.title, "name": self.source.name, "noun": self.source.noun, "steps": steps,
                    "lost": [{"name": key, "title": title} for key, title in self.lost()],
                    "kind": voice_cleanup.kinds()[0], "source": str(self.source.path), "wait": self.source.wait()}

    def preview(self, number):
        """A cleaned take as (kind of sound, bytes); without a take, the clip from before"""
        with self.lock:
            item = self._item(number)
            if item.key in self.cleaned:
                return "audio/wav", self.cleaned[item.key][1]
            path = self.source.base / item.clip if item.clip else None
            if path and path.is_file():
                return builder.SOUNDS[path.suffix[1:].lower()], path.read_bytes()
            raise RecorderError(f"{self.source.noun} {number} has no recording")

    # -- the page

    def show(self):
        """The built page to step through: the one that's built if it's current, or a new one"""
        with self.lock:
            if self.page and self.page.is_file():
                return self.page
            self.page = self.source.built()
            if not self.page:
                self.log(f"{self.source.name}: building the page to show ({self.source.wait()}) ...")
                self.scratch = self.scratch or Path(tempfile.mkdtemp(prefix="kj-recorder-"))
                self.page = self.source.build(self.scratch)
            return self.page

    def finish(self):
        """Write the clips, say whose each is, and build the page; gives what was done, for the page to show"""
        with self.lock:
            self.reload()  # the file as it is now: what was edited while recording is kept
            kind = voice_cleanup.kinds()[0]
            clips, written = {}, []
            for number, item in enumerate(self.items, 1):
                if item.key not in self.cleaned:
                    continue
                clips[number] = self.source.clip_name(number, item.key, kind)
                path = self.source.base / clips[number]
                signature = self._signature(item.key)
                if self.memory["written"].get(item.key) != signature or not path.is_file():
                    cleaned = self.cleaned[item.key][0]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    voice_cleanup.write(path, cleaned.samples, cleaned.rate)
                    self.memory["written"][item.key] = signature
                    written.append({"number": number, "title": item.title, "file": clips[number],
                                    "seconds": round(cleaned.seconds, 1), "bytes": path.stat().st_size,
                                    "notes": cleaned.notes})
            if not clips:
                raise RecorderError(f"no {self.source.noun} has a take yet")
            self._remember()
            self.source.record(clips, self.items)
            self.reload()
            self.log(f"{self.source.name}: building its page with its recordings ({self.source.wait()}) ...")
            try:
                page = self.source.build(self.output)
            except builder.WalkthroughError as error:
                raise RecorderError(f"The clips are written, but the page didn't build: {error}") from None
            self.page = page
            silent = [number for number, item in enumerate(self.items, 1) if not item.clip]
            self.log(f"{page}  ({page.stat().st_size / 1024:.0f} kB)")
            return {"written": written, "page": str(page), "bytes": page.stat().st_size, "silent": silent,
                    "kind": kind, "file": str(self.source.path), "state": self.state()}

    def close(self):
        if self.scratch:
            shutil.rmtree(self.scratch, ignore_errors=True)


def handler(session, token):
    """The class that answers the page's requests for one session"""

    class Handler(BaseHTTPRequestHandler):
        server_version = "kiloJouleRecorder"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # the terminal says what's built, not every request
            pass

        def send(self, status, kind, data):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def answer(self, value, status=200):
            self.send(status, "application/json", json.dumps(value).encode("utf-8"))

        def ours(self):
            """Only this computer's own page is answered: the address asked for is this server's
            (and what changes anything carries the page's token)"""
            return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

        def number(self, query):
            try:
                return int(query.get("step", [""])[0])
            except ValueError:
                raise RecorderError("which one?") from None

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if not self.ours():
                return self.send(403, "text/plain", b"not this computer's page")
            try:
                if url.path == "/":
                    page = PAGE.read_text(encoding="utf-8").replace("%%TOKEN%%", token)
                    return self.send(200, "text/html; charset=utf-8", page.encode("utf-8"))
                if url.path == "/walkthrough.html":
                    return self.send(200, "text/html; charset=utf-8", session.show().read_bytes())
                if url.path == "/api/state":
                    return self.answer(session.state())
                if url.path == "/favicon.ico":
                    return self.send(204, "image/x-icon", b"")
                if url.path == "/api/clip":
                    return self.send(200, *session.preview(self.number(query)))
            except RecorderError as error:
                return self.answer({"error": str(error)}, 400)
            except builder.WalkthroughError as error:
                return self.send(500, "text/plain; charset=utf-8", str(error).encode("utf-8"))
            self.send(404, "text/plain", b"not here")

        def do_POST(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 <= length <= MOST:
                self.close_connection = True  # what was sent isn't read
                return self.answer({"error": "the take is too long to send in one piece"}, 413)
            body = self.rfile.read(length)  # read before any answer, so the sender isn't cut off mid-sentence
            if not self.ours() or not secrets.compare_digest(self.headers.get("X-KJ-Token", ""), token):
                return self.send(403, "text/plain", b"not this computer's page")
            try:
                if url.path == "/api/take":
                    return self.answer(session.take(self.number(query), body))
                if url.path == "/api/trim":
                    keep = json.loads(body or b"{}").get("keep")
                    return self.answer(session.trim(self.number(query), keep))
                if url.path == "/api/fits":
                    return self.answer(session.fits(self.number(query)))
                if url.path == "/api/give":
                    return self.answer(session.give(self.number(query), str(json.loads(body or b"{}").get("name"))))
                if url.path == "/api/finish":
                    return self.answer(session.finish())
            except (RecorderError, builder.WalkthroughError) as error:
                return self.answer({"error": str(error)}, 400)
            except (ValueError, TypeError, AttributeError) as error:
                return self.answer({"error": f"not understood: {error}"}, 400)
            self.send(404, "text/plain", b"not here")

    return Handler


def serve(session, port=PORT):
    """A server for a session at 127.0.0.1, on ``port`` or, if that's taken, any that's free; and its address"""
    token = secrets.token_urlsafe(18)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(session, token))
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(session, token))
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file", type=Path, help="a walkthrough's Markdown file or notebook, or a deck of slides as a PDF")
    parser.add_argument("-o", "--output", type=Path,
                        help="where the built page goes (default: beside the file; for the docs' own "
                             "walkthroughs, docs/_static/walkthroughs)")
    parser.add_argument("--port", type=int, default=PORT, help=f"the port the page is at (default: {PORT})")
    parser.add_argument("--no-browser", action="store_true", help="don't open the page; print its address")
    defaults = voice_cleanup.Settings()
    parser.add_argument("--reduce", type=float, default=defaults.reduce,
                        help=f"dB the room's noise is turned down by (default: {defaults.reduce:g}; 0 leaves it)")
    parser.add_argument("--loudness", type=float, default=defaults.loudness,
                        help=f"each clip's loudness in LUFS (default: {defaults.loudness:g})")
    args = parser.parse_args(arguments)
    if not args.file.is_file():
        print(f"{args.file}: no such file")
        return 1
    try:
        session = Session(args.file, args.output,
                          voice_cleanup.Settings(reduce=args.reduce, loudness=args.loudness))
        session.show()
    except (builder.WalkthroughError, RecorderError) as error:
        print(error)
        return 1
    server, address = serve(session, args.port)
    kind = voice_cleanup.kinds()[0]
    noun = session.source.noun
    print(f"Recording {session.source.title!r}: {len(session.items)} {noun}s, at {address}")
    lost = session.lost()
    if lost:
        print(f"{len(lost)} recording{'s' if len(lost) > 1 else ''} with no {noun} now ("
              + ", ".join(title for _, title in lost[:4]) + (", ..." if len(lost) > 4 else "")
              + f"): kept, and the page can give one to a {noun}.")
    if kind == "wav":
        print("Clips will be WAV files, ten times an MP3's size: 'pip install soundfile' makes them MP3.")
    print("Ctrl+C here ends it. Takes are saved as they're stopped.")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
