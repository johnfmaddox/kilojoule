"""Record a walkthrough's narration: step through it in a browser and record
each step's text while it's on the screen

    python tools/record_walkthrough.py FILE [-o FOLDER] [--port N] [--no-browser]

It opens a page in the browser with the walkthrough and, above it, a
recorder: Record, Pause, Stop, Play, Start over, and a timeline of the take.
The take is for the step that's showing. Every take is saved when it's
stopped and cleaned at once (tools/voice_cleanup.py: filtered, its noise
turned down, cut to the speech, brought to one loudness), and Play plays it
cleaned, as it will sound in the walkthrough. The timeline shows the part
kept; its ends can be dragged when the cut isn't right.

**Save and build** then

- writes each step's clip beside the walkthrough's file, in a folder of the
  file's name: ``NAME/1-the-steps-heading.mp3`` (``.wav`` when the
  ``soundfile`` package isn't installed; MP3 is a tenth the size);
- names each clip in its step, ``![narration](NAME/1-….mp3)``, the way
  docs/walkthroughs.md describes;
- builds the page again, with the clips in it.

The takes as recorded are kept in ``NAME/takes``, which git is told to
leave out, so the recorder can be closed and opened again, and a clip cut
or cleaned another way later, without recording it again.

Nothing leaves the computer: the page talks only to this program, at
127.0.0.1. It needs what kiloJoule needs, and Edge, Chrome or Firefox.
"""

import argparse
import hashlib
import json
import re
import secrets
import shutil
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_walkthrough as builder  # noqa: E402
import voice_cleanup  # noqa: E402

PAGE = Path(__file__).with_name("walkthrough_recorder.html")
PORT = 8713  # the same each time, so the browser remembers that the microphone is allowed
#: the timeline's picture of a take: this many loudest-sample values, end to end
PEAKS = 1200
#: the longest take sent in one piece (bytes): half an hour at 48 kHz
MOST = 180_000_000


class RecorderError(Exception):
    """Something the recorder can't do; its message says what, for the page to show"""


def slug(title):
    """A step's heading as a file's name"""
    return re.sub(r"[^a-z0-9]+", "-", title.lower().replace("'", "")).strip("-")[:48].strip("-") or "step"


def slugs(walkthrough):
    """A name for each step, from its heading; a heading used twice gets a number"""
    found = []
    for step in walkthrough.steps:
        name, count = slug(step.title), 2
        while name in found:
            name, count = f"{slug(step.title)}-{count}", count + 1
        found.append(name)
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


class Session:
    """A walkthrough being recorded: its steps, their takes, and what's been written"""

    def __init__(self, source, output=None, settings=None, log=print):
        self.source = Path(source).resolve()
        self.name = self.source.stem
        self.settings = settings or voice_cleanup.Settings()
        self.log = log
        self.lock = threading.RLock()
        self.folder = self.source.parent / self.name
        self.takes = self.folder / "takes"
        if output is None:  # the docs' own walkthroughs build where the docs look; another, beside its file
            output = builder.BUILT if self.source.parent == builder.SOURCES else self.source.parent
        self.output = Path(output)
        self.walkthrough = builder.parse(self._text(), self.name)
        self.slugs = slugs(self.walkthrough)
        self.cleaned = {}  # a step's name: (the cleaned take, its preview as a WAV file, the timeline's peaks)
        self.memory = self._memory()
        self.page = None  # the built page the recorder shows
        self.scratch = None
        for name in self.slugs:
            if self._raw(name).is_file():
                try:
                    self._clean(name)
                except ValueError as error:
                    self.log(f"{self._raw(name)}: {error}")

    # -- files

    def _text(self):
        return self.source.read_bytes().decode("utf-8")

    def _raw(self, name):
        return self.takes / f"{name}.wav"

    def _memory(self):
        """What's remembered between runs: parts chosen by hand, and which takes are written as clips"""
        try:
            kept = json.loads((self.takes / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
        return {"keep": dict(kept.get("keep", {})), "written": dict(kept.get("written", {}))}

    def _remember(self):
        self.takes.mkdir(parents=True, exist_ok=True)
        ignore = self.takes / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# takes as recorded: large, and the clips beside this folder are what's used\n*\n",
                              encoding="utf-8", newline="\n")
        (self.takes / "session.json").write_text(json.dumps(self.memory, indent=1), encoding="utf-8", newline="\n")

    # -- takes

    def _clean(self, name):
        samples, rate = voice_cleanup.read(self._raw(name))
        keep = self.memory["keep"].get(name)
        cleaned = voice_cleanup.clean(samples, rate, self.settings, keep=tuple(keep) if keep else None)
        import numpy as np

        size = np.abs(samples)
        count = min(PEAKS, max(len(size), 1))
        edges = np.linspace(0, len(size), count + 1).astype(int)
        peaks = [round(float(size[a:b].max()) if b > a else 0.0, 3) for a, b in zip(edges[:-1], edges[1:])]
        self.cleaned[name] = (cleaned, voice_cleanup.wav(cleaned.samples, cleaned.rate), peaks)

    def _signature(self, name):
        """What a step's clip is made from: the take, the part kept, and how it's cleaned"""
        made = hashlib.sha1(self._raw(name).read_bytes())
        made.update(repr((self.memory["keep"].get(name), self.settings, voice_cleanup.kinds()[0])).encode())
        return made.hexdigest()

    def _step(self, number):
        if not 1 <= number <= len(self.slugs):
            raise RecorderError(f"the walkthrough has no step {number}")
        return self.slugs[number - 1]

    def take(self, number, data):
        """A step's new take, as a WAV file's bytes: saved, cleaned; the one before is kept as its .previous"""
        with self.lock:
            name = self._step(number)
            try:
                voice_cleanup.read(data)
            except ValueError as error:
                raise RecorderError(f"the take can't be read: {error}") from None
            self.takes.mkdir(parents=True, exist_ok=True)
            raw = self._raw(name)
            if raw.is_file():
                raw.replace(raw.with_suffix(".previous.wav"))
            raw.write_bytes(data)
            self.memory["keep"].pop(name, None)
            self._remember()
            self._clean(name)
            return self.state()["steps"][number - 1]

    def trim(self, number, keep=None):
        """Keep the part of a step's take between two times (seconds), or the part found when ``keep`` is None"""
        with self.lock:
            name = self._step(number)
            if name not in self.cleaned:
                raise RecorderError(f"step {number} has no take")
            if keep is None:
                self.memory["keep"].pop(name, None)
            else:
                start, end = sorted(float(value) for value in keep)
                if end - start < 0.1:
                    raise RecorderError("the part kept would be shorter than a tenth of a second")
                self.memory["keep"][name] = [round(start, 3), round(end, 3)]
            self._remember()
            self._clean(name)
            return self.state()["steps"][number - 1]

    def state(self):
        """What the page shows: every step, its take if it has one, and whether its clip is written"""
        with self.lock:
            steps = []
            for number, (step, name) in enumerate(zip(self.walkthrough.steps, self.slugs), 1):
                take = None
                if name in self.cleaned:
                    cleaned, _, peaks = self.cleaned[name]
                    signature = self._signature(name)
                    take = {"length": round(cleaned.length, 3), "start": round(cleaned.start, 3),
                            "end": round(cleaned.end, 3), "found": [round(value, 3) for value in cleaned.found],
                            "manual": cleaned.manual, "seconds": round(cleaned.seconds, 3),
                            "notes": cleaned.notes, "peaks": peaks, "version": signature[:12],
                            "written": self.memory["written"].get(name) == signature
                            and bool(step.voice) and (self.source.parent / step.voice).is_file()}
                steps.append({"number": number, "title": step.title, "name": name, "take": take,
                              "clip": step.voice if step.voice and (self.source.parent / step.voice).is_file() else ""})
            return {"title": self.walkthrough.title, "name": self.name, "steps": steps,
                    "kind": voice_cleanup.kinds()[0], "source": str(self.source)}

    def preview(self, number):
        """A step's cleaned take as (kind of sound, bytes); without a take, the clip its file names"""
        with self.lock:
            name = self._step(number)
            if name in self.cleaned:
                return "audio/wav", self.cleaned[name][1]
            step = self.walkthrough.steps[number - 1]
            path = self.source.parent / step.voice if step.voice else None
            if path and path.is_file():
                return builder.SOUNDS[path.suffix[1:].lower()], path.read_bytes()
            raise RecorderError(f"step {number} has no recording")

    # -- the page

    def show(self):
        """The built page to step through: the one that's built if it's of this file as it is now, or a new one"""
        with self.lock:
            if self.page and self.page.is_file():
                return self.page
            built = self.output / f"{self.name}.html"
            marked = f'content="{source_hash(self._text())}"'
            if built.is_file() and marked in built.read_text(encoding="utf-8")[:2000]:
                self.page = built
                return built
            self.log(f"{self.name}: running its steps to show them (a minute or two) ...")
            self.scratch = self.scratch or Path(tempfile.mkdtemp(prefix="kj-recorder-"))
            self.page = builder.build(self.source, self.scratch, None, gif=False, pdf=False, log=lambda _: None)[0]
            return self.page

    def finish(self):
        """Write the clips, name them in the file, and build the page; gives what was done, for the page to show"""
        with self.lock:
            text = self._text()
            now = builder.parse(text, self.name)
            if slugs(now) != self.slugs:
                raise RecorderError("the walkthrough's steps have changed since the recorder started: their "
                                    "headings aren't the same. Start the recorder again; the takes are kept.")
            kind = voice_cleanup.kinds()[0]
            clips, written = {}, []
            for number, (step, name) in enumerate(zip(now.steps, self.slugs), 1):
                if name not in self.cleaned:
                    continue
                named = step.voice if step.voice and step.voice.lower().endswith(f".{kind}") else ""
                clips[number] = named or f"{self.name}/{number}-{name}.{kind}"
                path = self.source.parent / clips[number]
                signature = self._signature(name)
                if self.memory["written"].get(name) != signature or not path.is_file():
                    cleaned = self.cleaned[name][0]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    voice_cleanup.write(path, cleaned.samples, cleaned.rate)
                    self.memory["written"][name] = signature
                    written.append({"number": number, "title": step.title, "file": clips[number],
                                    "seconds": round(cleaned.seconds, 1), "bytes": path.stat().st_size,
                                    "notes": cleaned.notes})
            if not clips:
                raise RecorderError("no step has a take yet")
            self._remember()
            changed = narrate(text, clips)
            if changed != text:
                self.source.write_bytes(changed.encode("utf-8"))
            self.walkthrough = builder.parse(changed, self.name)
            self.log(f"{self.name}: building its page with {len(clips)} recordings (a minute or two) ...")
            try:
                page = builder.build(self.source, self.output, None, gif=False, pdf=False, log=lambda _: None)[0]
            except builder.WalkthroughError as error:
                raise RecorderError(f"The clips are written and named in the file, but the page didn't build: "
                                    f"{error}") from None
            self.page = page
            silent = [number for number, step in enumerate(self.walkthrough.steps, 1) if not step.voice]
            self.log(f"{page}  ({page.stat().st_size / 1024:.0f} kB)")
            return {"written": written, "page": str(page), "bytes": page.stat().st_size, "silent": silent,
                    "kind": kind, "file": str(self.source), "state": self.state()}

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
            """Only this computer's own page is answered: the address asked for is this server's,
            and what changes anything carries the page's token"""
            host = self.headers.get("Host", "")
            return host.split(":")[0] in ("127.0.0.1", "localhost")

        def number(self, query):
            try:
                return int(query.get("step", [""])[0])
            except ValueError:
                raise RecorderError("which step?") from None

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
                if url.path == "/api/finish":
                    return self.answer(session.finish())
            except RecorderError as error:
                return self.answer({"error": str(error)}, 400)
            except (ValueError, TypeError) as error:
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
    parser.add_argument("file", type=Path, help="the walkthrough's Markdown file")
    parser.add_argument("-o", "--output", type=Path,
                        help="where the built page goes (default: docs/_static/walkthroughs for the docs' own "
                             "walkthroughs, and beside the file for any other)")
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
    except builder.WalkthroughError as error:
        print(error)
        return 1
    server, address = serve(session, args.port)
    kind = voice_cleanup.kinds()[0]
    print(f"Recording {session.walkthrough.title!r}: {len(session.slugs)} steps, at {address}")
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
