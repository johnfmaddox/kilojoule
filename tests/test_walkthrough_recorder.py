"""Recording a walkthrough's narration (tools/record_walkthrough.py) and cleaning a take
(tools/voice_cleanup.py): the cut to the speech, one loudness, the file's narration lines,
and what the recorder's page asks its program"""

import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
RATE = 48000

LESSON = """# A small one

What is asked.

```python setup
a = 1
```

## First thing's first

Say $x$ first.

```python
x = 1
```

## Then the second

![narration](old/second.m4a)

```python
## not a heading: a comment in the cell
y = 2
```

## Then the second

Said twice.
"""


def _tool(name):
    sys.path.insert(0, str(TOOLS))  # the recorder imports the builder and the cleanup by name
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cleanup():
    return sys.modules.get("voice_cleanup") or _tool("voice_cleanup")


@pytest.fixture(scope="module")
def recorder(cleanup):
    return _tool("record_walkthrough")


def _voice(seconds, size=0.2, seed=0):
    """Something shaped like speech: a pitched buzz with its harmonics, in syllables four a second"""
    t = np.arange(int(seconds * RATE)) / RATE
    buzz = sum(np.sin(2 * np.pi * 140 * n * t + n) / n for n in range(1, 20))
    syllables = 0.15 + 0.85 * np.abs(np.sin(2 * np.pi * 2 * t + seed)) ** 2
    said = buzz * syllables
    return size * said / np.abs(said).max()


def _take(before=1.5, said=4.0, after=2.0, size=0.2, room=0.002, clicks=(0.05, 0.8), seed=0):
    """A take: the room, something said, the room again; with the room's noise and a click or two"""
    random = np.random.default_rng(seed)
    take = np.concatenate([np.zeros(int(before * RATE)), _voice(said, size, seed), np.zeros(int(after * RATE))])
    take = take + room * random.standard_normal(len(take))
    for at in clicks:
        first, count = int(at * RATE), int(0.01 * RATE)
        take[first:first + count] += 0.4 * np.exp(-np.arange(count) / 50) * random.standard_normal(count)
    return take


def _decibels(samples):
    return 20 * np.log10(np.sqrt(np.mean(np.square(samples))) + 1e-12)


# -- cleaning a take


def test_loudness_is_the_broadcast_measure(cleanup):
    # a 997 Hz sine at full scale is -3.01 LUFS: the standard's own check
    tone = np.sin(2 * np.pi * 997 * np.arange(5 * RATE) / RATE)
    assert cleanup.loudness(tone, RATE) == pytest.approx(-3.01, abs=0.1)
    assert cleanup.loudness(tone / 10, RATE) == pytest.approx(-23.01, abs=0.1)
    assert cleanup.loudness(np.zeros(RATE), RATE) == -120.0


def test_a_take_is_cut_to_its_speech_with_margins(cleanup):
    cleaned = cleanup.clean(_take(), RATE)
    assert cleaned.start == pytest.approx(1.5 - 0.20, abs=0.08)
    assert cleaned.end == pytest.approx(5.5 + 0.30, abs=0.08)
    assert cleaned.length == pytest.approx(7.5)
    assert cleaned.seconds == pytest.approx(cleaned.end - cleaned.start, abs=0.01)
    assert not cleaned.manual and cleaned.found == (cleaned.start, cleaned.end)
    assert cleaned.notes == []
    assert cleaned.rate == 32000


def test_a_click_is_not_taken_for_speech(cleanup):
    # the button at the take's start, a key a second before the speech, the button at its end
    with_clicks = cleanup.clean(_take(before=3.0, clicks=(0.02, 1.0, 8.9)), RATE)
    without = cleanup.clean(_take(before=3.0, clicks=()), RATE)
    assert with_clicks.start == pytest.approx(without.start, abs=0.03)
    assert with_clicks.end == pytest.approx(without.end, abs=0.03)
    assert with_clicks.start > 2.5


def test_every_clip_is_one_loudness_under_the_ceiling(cleanup):
    quiet, loud = cleanup.clean(_take(size=0.03), RATE), cleanup.clean(_take(size=0.6), RATE)
    for cleaned in (quiet, loud):
        assert cleanup.loudness(cleaned.samples, cleaned.rate) == pytest.approx(-19, abs=1.0)
        assert np.abs(cleaned.samples).max() <= 10 ** (-1.5 / 20) + 1e-6
    assert cleanup.loudness(quiet.samples, quiet.rate) == pytest.approx(cleanup.loudness(loud.samples, loud.rate), abs=0.6)
    assert quiet.gain > loud.gain + 20


def test_the_rooms_noise_is_turned_down(cleanup):
    take = _take(room=0.004)
    cleaned = cleanup.clean(take, RATE)
    plain = cleanup.clean(take, RATE, cleanup.Settings(reduce=0))
    # the margin before the speech is the room alone
    margin = slice(int(0.03 * cleaned.rate), int(0.14 * cleaned.rate))
    assert _decibels(cleaned.samples[margin]) < _decibels(plain.samples[margin]) - 8
    # and the speech is as it was: the two differ by far less than the speech's own size
    middle = slice(int(1.0 * cleaned.rate), int(3.5 * cleaned.rate))
    assert _decibels(cleaned.samples[middle] - plain.samples[middle]) < _decibels(plain.samples[middle]) - 15


def test_the_clip_starts_and_ends_at_nothing(cleanup):
    cleaned = cleanup.clean(_take(), RATE)
    assert abs(cleaned.samples[0]) < 1e-6 and abs(cleaned.samples[-1]) < 1e-6


def test_what_to_check_is_said(cleanup):
    clipped = cleanup.clean(np.clip(_take() * 8, -1, 1), RATE)
    assert any("clipped" in note for note in clipped.notes)
    room = 0.002 * np.random.default_rng(0).standard_normal(3 * RATE)
    nothing = cleanup.clean(room, RATE)
    assert any("No speech" in note for note in nothing.notes)
    assert (nothing.start, nothing.end) == (0.0, 3.0) and nothing.gain == 0.0  # the room isn't made loud
    edge = cleanup.clean(_take(before=0.0, clicks=()), RATE)
    assert any("starts with the take" in note for note in edge.notes) and edge.start == 0.0
    edge = cleanup.clean(_take(after=0.0, clicks=()), RATE)
    assert any("runs to the take's end" in note for note in edge.notes)
    noisy = cleanup.clean(_take(room=0.02, size=0.2), RATE)
    assert any("above the room" in note for note in noisy.notes)
    assert cleanup.clean(np.zeros(0), RATE).notes == ["The take is empty."]


def test_the_part_kept_can_be_given(cleanup):
    take = _take()
    cleaned = cleanup.clean(take, RATE, keep=(2.0, 4.5))
    assert cleaned.manual and (cleaned.start, cleaned.end) == (2.0, 4.5)
    assert cleaned.seconds == pytest.approx(2.5, abs=0.01)
    assert cleaned.found == cleanup.clean(take, RATE).found  # what was found is still said
    assert cleanup.loudness(cleaned.samples, cleaned.rate) == pytest.approx(-19, abs=1.0)
    # past the take's ends is its ends; a part too short to hear is the part found
    assert cleanup.clean(take, RATE, keep=(-1, 99)).end == pytest.approx(7.5)
    assert not cleanup.clean(take, RATE, keep=(3.0, 3.01)).manual


def test_wav_files_are_read_and_written(cleanup, tmp_path):
    samples = _voice(1.0)
    path = cleanup.write(tmp_path / "clip.wav", samples, RATE)
    back, rate = cleanup.read(path)
    assert rate == RATE and len(back) == len(samples)
    assert np.abs(back - samples).max() < 1e-4
    both = np.stack([samples, -samples * 0.5], axis=1)  # two channels are read as their mean
    import wave

    with wave.open(str(tmp_path / "two.wav"), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((both * 32767).round().astype("<i2").tobytes())
    back, _ = cleanup.read(tmp_path / "two.wav")
    assert np.abs(back - samples * 0.25).max() < 1e-4
    assert cleanup.clean(both, RATE).length == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cleanup.read(b"not a recording")
    assert cleanup.kinds()[-1] in ("wav", "flac") and "wav" in cleanup.kinds()


def test_a_clip_is_written_as_mp3_with_soundfile(cleanup, tmp_path):
    pytest.importorskip("soundfile")
    cleaned = cleanup.clean(_take(), RATE)
    path = cleanup.write(tmp_path / "clip.mp3", cleaned.samples, cleaned.rate)
    assert path.read_bytes()[:3] in (b"ID3", b"\xff\xf3\xc4") or path.read_bytes()[0] == 0xFF
    assert path.stat().st_size < 0.2 * len(cleanup.wav(cleaned.samples, cleaned.rate))
    back, rate = cleanup.read(path)
    assert rate == cleaned.rate and len(back) / rate == pytest.approx(cleaned.seconds, abs=0.1)


def test_the_cleanup_runs_from_the_command_line(cleanup, tmp_path, capsys):
    cleanup.write(tmp_path / "take.wav", np.clip(_take() * 8, -1, 1), RATE)
    assert cleanup.main([str(tmp_path / "take.wav"), "-o", str(tmp_path / "clip.wav")]) == 0
    said = capsys.readouterr().out
    assert "clip.wav" in said and "check: The microphone clipped" in said
    assert cleanup.read(tmp_path / "clip.wav")[1] == 32000
    assert cleanup.main([str(tmp_path / "none.wav")]) == 1


# -- the walkthrough's file


def test_a_steps_name_comes_from_its_heading(recorder):
    assert recorder.slug("Start from what's asked") == "start-from-whats-asked"
    assert recorder.slug("Nu = hL/k: the definition!") == "nu-hl-k-the-definition"
    assert recorder.slug("???") == "step"
    assert len(recorder.slug("word " * 40)) <= 48
    walkthrough = recorder.builder.parse(LESSON, "small")
    assert recorder.slugs(walkthrough) == ["first-things-first", "then-the-second", "then-the-second-2"]


def test_recordings_are_named_in_the_file(recorder):
    changed = recorder.narrate(LESSON, {1: "small/1-first.mp3", 2: "small/2 second.mp3"})
    walkthrough = recorder.builder.parse(changed, "small")
    assert [step.voice for step in walkthrough.steps] == ["small/1-first.mp3", "small/2 second.mp3", ""]
    assert "## First thing's first\n\n![narration](small/1-first.mp3)\n\nSay $x$ first." in changed
    assert "![narration](small/2%20second.mp3)" in changed and "old/second.m4a" not in changed
    # nothing else is different: the steps' text and code are what they were
    before = recorder.builder.parse(LESSON, "small")
    assert [(s.title, s.text, s.adds) for s in walkthrough.steps] == [(s.title, s.text, s.adds) for s in before.steps]
    assert recorder.narrate(changed, {1: "small/1-first.mp3", 2: "small/2 second.mp3"}) == changed
    # the third step is found past the '## ' that is a line of the second's code
    third = recorder.narrate(LESSON, {3: "small/3.mp3"})
    assert third.endswith("## Then the second\n\n![narration](small/3.mp3)\n\nSaid twice.\n")
    with pytest.raises(recorder.RecorderError):
        recorder.narrate(LESSON, {4: "small/4.mp3"})


def test_the_files_line_endings_and_front_matter_are_kept(recorder):
    windows = ("---\ntitle: T\n---\n" + LESSON).replace("\n", "\r\n")
    changed = recorder.narrate(windows, {1: "a.mp3"})
    assert "\n" not in changed.replace("\r\n", "")
    assert changed.startswith("---\r\ntitle: T\r\n---\r\n")
    assert recorder.builder.parse(changed, "small").steps[0].voice == "a.mp3"


# -- a session


@pytest.fixture
def session(recorder, tmp_path, monkeypatch):
    source = tmp_path / "small.md"
    source.write_bytes(LESSON.encode("utf-8"))
    built = []

    def build(path, folder, program=None, gif=True, pdf=True, paper="letter", log=print):
        # the page's building is the builder's own tests' business: here, that it's asked for
        walkthrough = recorder.builder.parse(path.read_text(encoding="utf-8"), path.stem)
        recorder.builder.voices(walkthrough, path.parent)  # every recording named is there
        page = Path(folder) / f"{path.stem}.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        marked = recorder.source_hash(path.read_text(encoding="utf-8"))
        page.write_text(f'<meta name="kj-walkthrough-source" content="{marked}">', encoding="utf-8")
        built.append((page, gif, pdf))
        return [page]

    monkeypatch.setattr(recorder.builder, "build", build)
    made = recorder.Session(source, log=lambda _: None)
    made.built = built
    yield made
    made.close()


def _wav(recorder, **how):
    return recorder.voice_cleanup.wav(_take(**how), RATE)


def test_a_take_is_saved_and_cleaned(recorder, session):
    assert [step["take"] for step in session.state()["steps"]] == [None, None, None]
    step = session.take(1, _wav(recorder))
    take = step["take"]
    assert step["name"] == "first-things-first" and not take["written"] and not take["manual"]
    assert take["length"] == pytest.approx(7.5) and take["start"] == pytest.approx(1.3, abs=0.08)
    assert take["seconds"] == pytest.approx(take["end"] - take["start"], abs=0.01)
    assert len(take["peaks"]) == recorder.PEAKS and 0 < max(take["peaks"]) <= 1
    raw = session.takes / "first-things-first.wav"
    assert raw.is_file() and (session.takes / ".gitignore").read_text(encoding="utf-8").strip().endswith("*")
    kind, sound = session.preview(1)
    assert kind == "audio/wav" and recorder.voice_cleanup.read(sound)[1] == 32000
    # a second take takes its place, and the first is kept beside it
    again = session.take(1, _wav(recorder, said=2.0, seed=1))["take"]
    assert again["version"] != take["version"] and again["length"] == pytest.approx(5.5)
    assert raw.with_suffix(".previous.wav").is_file()
    with pytest.raises(recorder.RecorderError):
        session.take(1, b"not a recording")
    with pytest.raises(recorder.RecorderError):
        session.take(9, _wav(recorder))
    with pytest.raises(recorder.RecorderError):
        session.preview(1 + 2)  # the third step has no recording at all


def test_the_part_kept_is_set_by_hand_and_found_again(recorder, session):
    found = session.take(1, _wav(recorder))["take"]
    cut = session.trim(1, [4.5, 2.0])["take"]  # either way round
    assert cut["manual"] and (cut["start"], cut["end"]) == (2.0, 4.5) and cut["found"] == found["found"]
    assert cut["version"] != found["version"]
    again = recorder.Session(session.source, log=lambda _: None)  # it's remembered by the next run
    assert again.state()["steps"][0]["take"]["start"] == 2.0
    back = session.trim(1, None)["take"]
    assert not back["manual"] and back["start"] == found["start"]
    with pytest.raises(recorder.RecorderError):
        session.trim(1, [2.0, 2.05])
    with pytest.raises(recorder.RecorderError):
        session.trim(2, [1, 2])  # no take
    session.take(2, _wav(recorder))
    session.trim(2, [2.0, 4.0])
    assert not session.take(2, _wav(recorder, seed=3))["take"]["manual"]  # a new take is found afresh


def test_finishing_writes_the_clips_names_them_and_builds(recorder, session):
    with pytest.raises(recorder.RecorderError):
        session.finish()  # nothing to write
    session.take(1, _wav(recorder))
    session.take(2, _wav(recorder, seed=2))
    done = session.finish()
    kind = recorder.voice_cleanup.kinds()[0]
    files = [f"small/1-first-things-first.{kind}", f"small/2-then-the-second.{kind}"]
    assert [one["file"] for one in done["written"]] == files
    assert all((session.source.parent / file).stat().st_size > 1000 for file in files)
    text = session.source.read_text(encoding="utf-8")
    assert all(f"![narration]({file})" in text for file in files) and "old/second.m4a" not in text
    assert done["silent"] == [3] and done["kind"] == kind
    page, gif, pdf = session.built[-1]
    assert str(page) == done["page"] and page.parent == session.source.parent and not gif and not pdf
    assert [bool(step["take"] and step["take"]["written"]) for step in done["state"]["steps"]] == [True, True, False]
    assert session.show() == page  # the page the recorder shows is now the one built

    # nothing changed: nothing is written again, and the file is as it is
    assert session.finish()["written"] == [] and session.source.read_text(encoding="utf-8") == text
    # a part set by hand makes its clip one to write again, under the same name
    assert not session.trim(2, [2.0, 4.0])["take"]["written"]
    again = session.finish()
    assert [one["file"] for one in again["written"]] == files[1:] and again["written"][0]["seconds"] == 2.0
    assert session.source.read_text(encoding="utf-8") == text

    # the next run knows the clips are written
    later = recorder.Session(session.source, log=lambda _: None)
    assert [bool(step["take"] and step["take"]["written"]) for step in later.state()["steps"]] == [True, True, False]
    assert later.show() == page and len(session.built) == 3  # and shows the built page: it's of the file as it is


def test_a_recording_from_before_is_shown_and_played(recorder, session):
    old = session.source.parent / "old"
    old.mkdir()
    (old / "second.m4a").write_bytes(b"sound")
    state = recorder.Session(session.source, log=lambda _: None)
    step = state.state()["steps"][1]
    assert step["clip"] == "old/second.m4a" and step["take"] is None
    assert state.preview(2) == ("audio/mp4", b"sound")


def test_steps_changed_under_the_recorder_are_not_written_to(recorder, session):
    session.take(1, _wav(recorder))
    text = session.source.read_text(encoding="utf-8").replace("## First thing's first", "## A new first heading")
    session.source.write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(recorder.RecorderError, match="steps have changed"):
        session.finish()
    assert session.source.read_text(encoding="utf-8") == text and not session.built


def test_the_docs_walkthroughs_build_where_the_docs_look(recorder, session, tmp_path):
    assert session.output == tmp_path
    source = recorder.builder.SOURCES / "cooling-a-plate.md"
    assert recorder.Session(source, log=lambda _: None).output == recorder.builder.BUILT
    assert recorder.Session(session.source, tmp_path / "out", log=lambda _: None).output == tmp_path / "out"


# -- what the page asks the program


@pytest.fixture
def served(recorder, session):
    server, address = recorder.serve(session, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page = urllib.request.urlopen(address).read().decode("utf-8")
    token = page.split('const TOKEN = "')[1].split('"')[0]

    def ask(path, data=None, headers=None, method=None):
        request = urllib.request.Request(address + path, data=data, method=method,
                                         headers={"X-KJ-Token": token} if headers is None else headers)
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.headers.get("Content-Type"), response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type"), error.read()

    yield ask
    server.shutdown()
    server.server_close()


def test_the_page_and_its_program(recorder, session, served):
    (session.source.parent / "old").mkdir()  # the second step's recording from before
    (session.source.parent / "old" / "second.m4a").write_bytes(b"sound")
    status, kind, page = served("")
    assert status == 200 and kind.startswith("text/html") and b"%%TOKEN%%" not in page and b'id="timeline"' in page
    status, _, state = served("api/state")
    assert status == 200 and [step["title"] for step in json.loads(state)["steps"]][0] == "First thing's first"
    status, _, shown = served("walkthrough.html")
    assert status == 200 and b"kj-walkthrough-source" in shown

    status, _, answer = served("api/take?step=1", _wav(recorder))
    assert status == 200 and json.loads(answer)["take"]["seconds"] > 3
    status, kind, sound = served("api/clip?step=1")
    assert (status, kind) == (200, "audio/wav") and sound[:4] == b"RIFF"
    status, _, answer = served("api/trim?step=1", json.dumps({"keep": [2, 4]}).encode())
    assert status == 200 and json.loads(answer)["take"]["manual"]
    status, _, answer = served("api/trim?step=1", b"{}")
    assert status == 200 and not json.loads(answer)["take"]["manual"]
    status, _, answer = served("api/finish", b"")
    assert status == 200 and len(json.loads(answer)["written"]) == 1

    # what's wrong is said, for the page to show
    status, _, answer = served("api/take?step=1", b"noise")
    assert status == 400 and "can't be read" in json.loads(answer)["error"]
    assert served("api/take?step=x", _wav(recorder))[0] == 400
    assert served("api/clip?step=3")[0] == 400
    assert served("api/trim?step=1", b"not json")[0] == 400
    assert served("api/nothing")[0] == 404 and served("api/nothing", b"")[0] == 404


def test_only_this_computers_page_changes_anything(recorder, session, served):
    assert served("api/take?step=1", _wav(recorder), headers={})[0] == 403  # no token
    assert served("api/finish", b"", headers={"X-KJ-Token": "guessed"})[0] == 403
    # a page elsewhere that reaches this address by another name is turned away
    assert served("api/state", headers={"Host": "elsewhere.example"})[0] == 403
    assert served("api/take?step=1", _wav(recorder), headers={"Host": "elsewhere.example"})[0] == 403
    assert session.state()["steps"][0]["take"] is None
